"""ADORE agent: iterative relevance feedback query reformulation.

Each round:
  1. Reformulator generates pseudo-passages (Round 1: zero-shot;
     Rounds 2+: feedback-conditioned, guided by graded judge evidence).
  2. Searcher issues a BM25 query built from the pseudo-passages and
     returns the top-k documents.
  3. Judge scores newly-retrieved documents (0-3, UMBRELA) against the
     original query, partitioning evidence into relevance tiers.

After termination, the pseudo-passages from the **final round** — the most
corpus-calibrated, generated with full feedback — are used to build one last
BM25 query. The top-k results of that retrieval are the ADORE output written
to the TREC run file.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from .query_expansion import build_mugi_query
from .schemas import Document, JudgeResult, Round, SearchHistory
from .tools.judge import Judge
from .tools.reformulator import Reformulator
from .tools.searcher import Searcher

logger = logging.getLogger(__name__)

TRACE_TOP_K = 10


class ADOREAgent:
    """Per-query orchestrator. Instantiate once per benchmark; call `run` per query."""

    def __init__(
        self,
        searcher: Searcher,
        judge: Judge,
        reformulator: Reformulator,
        *,
        max_rounds: int = 5,
        judge_depth: int = 10,
        termination_all_score_3: bool = True,
        termination_coverage_saturation: bool = True,
        saturation_min_new_docs: int = 1,
        saturation_consecutive_rounds: int = 2,
        evidence_scope: str = "previous_round",
    ):
        self.searcher = searcher
        self.judge = judge
        self.reformulator = reformulator
        self.max_rounds = max_rounds
        self.judge_depth = judge_depth
        self.termination_all_score_3 = termination_all_score_3
        self.termination_coverage_saturation = termination_coverage_saturation
        self.saturation_min_new_docs = saturation_min_new_docs
        self.saturation_consecutive_rounds = saturation_consecutive_rounds
        self.evidence_scope = evidence_scope

    # ----------------------------------------------------------- helpers

    def _accumulate_usage(self, hist: SearchHistory, usage: dict[str, Any]) -> None:
        for k, v in usage.items():
            if k in hist.usage:
                hist.usage[k] = (hist.usage[k] or 0) + (v or 0)

    def _filter_new(
        self, docs: list[Document], seen: set[str]
    ) -> tuple[list[Document], list[Document]]:
        new, dupes = [], []
        for d in docs:
            (dupes if d.doc_id in seen else new).append(d)
        return new, dupes

    def _termination_after_round(
        self,
        rd: Round,
        n_new: int,
        prev_low_new_streak: int,
    ) -> tuple[str | None, int]:
        """Return (reason_or_None, updated_streak)."""
        if (
            self.termination_all_score_3
            and rd.judge_results
            and all((jr.score or 0) == 3 for jr in rd.judge_results.values())
        ):
            return "quality_saturation", prev_low_new_streak

        if self.termination_coverage_saturation:
            streak = prev_low_new_streak + 1 if n_new < self.saturation_min_new_docs else 0
            if streak >= self.saturation_consecutive_rounds:
                return "coverage_saturation", streak
            return None, streak

        return None, prev_low_new_streak

    def _evidence_scope(self, hist: SearchHistory) -> tuple[dict[str, str], dict[str, int]]:
        """Select which judged documents to expose to the reformulator."""
        if self.evidence_scope == "previous_round" and hist.rounds:
            prev_ids = set(hist.rounds[-1].retrieved_doc_ids)
            return (
                {d: s for d, s in hist.doc_snippets.items() if d in prev_ids},
                {d: s for d, s in hist.doc_judge_scores.items() if d in prev_ids},
            )
        if self.evidence_scope == "previous_round_new" and hist.rounds:
            prev_new = set(hist.rounds[-1].new_doc_ids)
            return (
                {d: s for d, s in hist.doc_snippets.items() if d in prev_new},
                {d: s for d, s in hist.doc_judge_scores.items() if d in prev_new},
            )
        return hist.doc_snippets, hist.doc_judge_scores

    # -------------------------------------------------------------- main

    def run(self, query_id: str, query: str) -> SearchHistory:
        """Run the full ADORE loop for one query. Returns a completed SearchHistory."""
        hist = SearchHistory(query_id=query_id, original_query=query)
        t0 = time.time()
        low_new_streak = 0

        for round_idx in range(1, self.max_rounds + 1):
            rd = Round(round_idx=round_idx)

            # ---- Reformulator ------------------------------------------------
            if round_idx == 1:
                expanded, refs, meta = self.reformulator.reformulate_round1(query)
            else:
                scope_snippets, scope_scores = self._evidence_scope(hist)
                expanded, refs, meta = self.reformulator.reformulate_iter(
                    q0=query,
                    rounds_so_far=hist.rounds,
                    doc_snippets=scope_snippets,
                    doc_judge_scores=scope_scores,
                    doc_best_bm25=hist.doc_best_bm25,
                )

            rd.pseudo_refs = refs
            rd.expanded_query = expanded
            rd.reformulator_meta = {k: v for k, v in meta.items() if k != "usage"}
            self._accumulate_usage(hist, meta.get("usage", {}))

            # ---- Searcher ----------------------------------------------------
            try:
                docs = self.searcher.search(expanded)
            except Exception as e:
                logger.exception("Searcher error round %d qid=%s: %s", round_idx, query_id, e)
                docs = []
            hist.usage["bm25_calls"] = (hist.usage.get("bm25_calls", 0) or 0) + 1

            rd.retrieved_doc_ids = [d.doc_id for d in docs]
            for d in docs:
                prev = hist.doc_best_bm25.get(d.doc_id, float("-inf"))
                if d.bm25_score > prev:
                    hist.doc_best_bm25[d.doc_id] = float(d.bm25_score)
                rd.bm25_scores[d.doc_id] = float(d.bm25_score)

            # ---- Dedup -------------------------------------------------------
            new_docs, dup_docs = self._filter_new(docs, hist.seen_doc_ids)
            rd.n_new_docs_pool = len(new_docs)
            rd.duplicate_count = len(dup_docs)

            top_retrieved = docs[:TRACE_TOP_K]
            new_in_top, _ = self._filter_new(top_retrieved, hist.seen_doc_ids)
            rd.new_doc_ids = [d.doc_id for d in new_in_top]

            docs_to_judge = sorted(new_in_top, key=lambda d: d.bm25_score, reverse=True)[
                : self.judge_depth
            ]

            # ---- Judge -------------------------------------------------------
            judge_results: list[JudgeResult] = []
            judge_usage: dict[str, Any] = {}
            if docs_to_judge:
                try:
                    judge_results, judge_usage = self.judge.judge_batch(query, docs_to_judge)
                except Exception as e:
                    logger.exception("Judge error round %d qid=%s: %s", round_idx, query_id, e)
                    judge_results = [
                        JudgeResult(
                            doc_id=d.doc_id,
                            score=None,
                            raw_output=f"ERROR: {e}",
                            model=self.judge.model,
                            parse_failed=True,
                        )
                        for d in docs_to_judge
                    ]
            self._accumulate_usage(hist, judge_usage)

            # ---- Update history ----------------------------------------------
            for d, jr in zip(docs_to_judge, judge_results):
                rd.judge_results[d.doc_id] = jr
                hist.seen_doc_ids.add(d.doc_id)
                hist.doc_snippets[d.doc_id] = d.content
                effective_score = jr.score if jr.score is not None else 0
                if effective_score > hist.doc_judge_scores.get(d.doc_id, -1):
                    hist.doc_judge_scores[d.doc_id] = effective_score
                if jr.parse_failed:
                    hist.doc_judge_parse_failed.add(d.doc_id)
            hist.rounds.append(rd)

            logger.info(
                "[qid=%s round=%d] retrieved=%d new_top10=%d scores=%s",
                query_id, round_idx, len(rd.retrieved_doc_ids),
                len(rd.new_doc_ids),
                {s: sum(1 for jr in rd.judge_results.values() if (jr.score or 0) == s)
                 for s in range(4)},
            )

            # ---- Termination check -------------------------------------------
            reason, low_new_streak = self._termination_after_round(
                rd, len(rd.new_doc_ids), low_new_streak
            )
            if reason is not None:
                hist.termination_reason = reason
                break
        else:
            hist.termination_reason = "round_budget"

        # ---- Final retrieval: last-round pseudo-passages → BM25 query ----
        # The final round's pseudo-passages are the most corpus-calibrated:
        # generated with full feedback from all prior rounds' judge scores.
        # One final BM25 retrieval over those passages is the ADORE output.
        last_round_refs: list[str] = hist.rounds[-1].pseudo_refs if hist.rounds else []

        if last_round_refs:
            try:
                final_query, _ = build_mugi_query(
                    query, last_round_refs, alpha=self.reformulator.alpha
                )
                hist.final_query = final_query
                final_docs = self.searcher.search(final_query)
                hist.final_ranking = [(d.doc_id, d.bm25_score) for d in final_docs]
                hist.usage["bm25_calls"] = (hist.usage.get("bm25_calls", 0) or 0) + 1
            except Exception as e:
                logger.exception("Final retrieval failed for qid=%s: %s", query_id, e)
                hist.final_query = query
                hist.final_ranking = []
        else:
            hist.final_query = query
            hist.final_ranking = []

        hist.usage["wall_time_seconds"] = round(time.time() - t0, 2)
        return hist


def persist_trace(history: SearchHistory, path: str | Path) -> None:
    """Write a per-query trace JSON."""
    out = history.to_dict()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
