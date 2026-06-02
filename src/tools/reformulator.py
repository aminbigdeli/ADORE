"""Reformulator: zero-shot (round 1) and feedback-conditioned (rounds 2+) query reformulation.

Round 1 — zero-shot reformulation:
  K pseudo-passages are generated without any retrieval feedback and combined
  into a BM25 query using an alpha-repetition formula that balances original
  query weight against the longer pseudo-passage text.

Round 2+ — feedback-conditioned reformulation:
  The reformulator receives the original query, all prior pseudo-passages, and
  the judged document pool partitioned into relevance tiers (score 0-3). It
  generates K new pseudo-passages that target uncovered aspects of the query
  while reinforcing the lexical patterns of highly-relevant documents and
  suppressing BM25 false positives.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

import querygym as qg

from ..llm_client import LLMClient
from ..query_expansion import build_mugi_query
from ..schemas import Round

logger = logging.getLogger(__name__)


class PseudoPassages(BaseModel):
    passages: list[str] = Field(default_factory=list)


# Built-in fallback prompt (overridden by iter_prompt_yaml when provided).
_ITER_SYSTEM = (
    "You are a search reformulation expert. You write natural-English pseudo-"
    "passages used to expand BM25 queries."
)

_ITER_USER = """You are improving search coverage for an information retrieval task. Your job is to generate a pseudo-passage that, when concatenated with the original query and used as a BM25 search, retrieves documents NOT yet seen and better addresses aspects of the query underserved by previous retrievals.

ORIGINAL QUERY: {q0}

PREVIOUS REFORMULATIONS (round 1 to round {i_minus_1}):
{previous_reformulations_block}

DOCUMENTS RETRIEVED AND JUDGED SO FAR (deduplicated):

  Highly relevant (score 3) -- already covered, do NOT duplicate:
{score3_block}

  Relevant (score 2):
{score2_block}

  Marginally relevant (score 1) -- these matched lexically but missed the intent:
{score1_block}

  Irrelevant (score 0) -- BM25 false positives, suppress these patterns:
{score0_block}

YOUR TASK:
Generate one NEW pseudo-passage that:
  1. Covers an aspect of the query that the score-3 documents above do NOT address.
  2. Uses vocabulary and phrasings DIFFERENT from previous reformulations (otherwise BM25 will return the same documents).
  3. Avoids the topical patterns of the score-0 (irrelevant) documents -- those are BM25 false positives we want to suppress.
  4. Is concise, informative, and natural English (like a real document passage, 3-5 sentences).

Return ONLY the pseudo-passage text, nothing else.
"""

_DEFAULT_EVIDENCE_MAX_CHARS: dict[int, int] = {3: 1200, 2: 800, 1: 400, 0: 400}


def _load_iter_prompt_yaml(path: str | Path | None) -> tuple[str, str] | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        logger.warning("iter_prompt_yaml not found (%s); using built-in prompts", p)
        return None
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    system = data.get("system")
    user = data.get("user")
    if not isinstance(system, str) or not isinstance(user, str):
        return None
    return system.strip(), user.strip()


class Reformulator:
    """Zero-shot (round 1) and feedback-conditioned (rounds 2+) query reformulator."""

    def __init__(
        self,
        llm: LLMClient,
        model: str,
        *,
        k_pseudo_refs: int = 5,
        alpha: int = 5,
        temperature: float = 1.0,
        max_tokens: int = 128,
        round1_temperature: float = 1.0,
        round1_max_tokens: int = 128,
        num_threads: int = 4,
        iter_prompt_yaml: str | Path | None = None,
        evidence_max_chars: int | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.llm = llm
        self.model = model
        self.k = k_pseudo_refs
        self.alpha = alpha
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_threads = max(1, num_threads)
        self.evidence_max_chars = evidence_max_chars

        loaded = _load_iter_prompt_yaml(iter_prompt_yaml)
        self._iter_system, self._iter_user_template = loaded or (_ITER_SYSTEM, _ITER_USER)

        llm_config: dict[str, Any] = {
            "temperature": round1_temperature,
            "max_tokens": round1_max_tokens,
        }
        if base_url:
            llm_config["base_url"] = base_url
        if api_key:
            llm_config["api_key"] = api_key

        self._qg_mugi = qg.create_reformulator(
            "mugi",
            model=model,
            params={
                "num_docs": k_pseudo_refs,
                "adaptive_times": alpha,
                "temperature": round1_temperature,
                "max_tokens": round1_max_tokens,
                "parallel": num_threads > 1,
            },
            llm_config=llm_config,
        )
        logger.info(
            "Reformulator: model=%s k=%d alpha=%d temp_r1=%.1f temp_r2+=%.1f",
            model, k_pseudo_refs, alpha, round1_temperature, temperature,
        )

    # ---------------------------------------------------------------- Round 1

    def reformulate_round1(self, q0: str) -> tuple[str, list[str], dict[str, Any]]:
        """Zero-shot reformulation (round 1). Returns (expanded_query, pseudo_refs, meta)."""
        query_item = qg.QueryItem(qid="round1", text=q0)
        result = self._qg_mugi.reformulate(query_item)
        pseudo_refs: list[str] = result.metadata.get("pseudo_docs", [])
        meta = {
            "mode": "zero_shot",
            "k": self.k,
            "alpha": self.alpha,
            "usage": {
                "llm_calls": len(pseudo_refs),
                "input_tokens": 0,
                "output_tokens": 0,
                "estimated_usd": 0.0,
            },
        }
        return result.reformulated, pseudo_refs, meta

    # --------------------------------------------------------------- Round 2+

    def _evidence_chars(self, score: int) -> int:
        if self.evidence_max_chars is not None:
            return self.evidence_max_chars
        return _DEFAULT_EVIDENCE_MAX_CHARS.get(score, 800)

    @staticmethod
    def _format_doc_block(docs: list[tuple[str, str]], max_chars: int) -> str:
        if not docs:
            return "    (none)\n"
        lines = []
        for doc_id, snippet in docs:
            s = (snippet or "").replace("\n", " ").strip()
            if len(s) > max_chars:
                s = s[: max_chars - 1] + "..."
            lines.append(f'    [doc_id {doc_id}] "{s}"')
        return "\n".join(lines) + "\n"

    @staticmethod
    def _format_previous_reformulations(rounds: list[Round], preview_chars: int = 200) -> str:
        if not rounds:
            return "  (none)\n"
        lines = []
        for r in rounds:
            lines.append(f"  Round {r.round_idx} pseudo-passages:")
            for i, p in enumerate(r.pseudo_refs, start=1):
                preview = (p or "").replace("\n", " ").strip()
                if len(preview) > preview_chars:
                    preview = preview[: preview_chars - 1] + "..."
                lines.append(f'    P{r.round_idx}.{i}: "{preview}"')
        return "\n".join(lines) + "\n"

    def _generate_one_passage(
        self, user_prompt: str, idx: int, round_num: int
    ) -> tuple[str, int, int, float]:
        messages = [
            {"role": "system", "content": self._iter_system},
            {"role": "user", "content": user_prompt},
        ]
        res = self.llm.chat_text(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            cache_namespace=f"adore_iter_r{round_num}_idx{idx}",
        )
        text = (res.text or "").strip().strip('"').strip("'")
        return text, res.input_tokens, res.output_tokens, res.usd

    def reformulate_iter(
        self,
        q0: str,
        rounds_so_far: list[Round],
        doc_snippets: dict[str, str],
        doc_judge_scores: dict[str, int],
        doc_best_bm25: dict[str, float] | None = None,
    ) -> tuple[str, list[str], dict[str, Any]]:
        """Feedback-conditioned reformulation (rounds 2+).

        Returns (expanded_query, pseudo_refs, meta).
        """
        by_score: dict[int, list[tuple[str, str]]] = {0: [], 1: [], 2: [], 3: []}
        for doc_id, score in doc_judge_scores.items():
            snippet = doc_snippets.get(doc_id, "")
            by_score.setdefault(score, []).append((doc_id, snippet))

        previous_block = self._format_previous_reformulations(rounds_so_far)
        round_num = len(rounds_so_far) + 1

        user_prompt = self._iter_user_template.format(
            q0=q0,
            i_minus_1=len(rounds_so_far),
            previous_reformulations_block=previous_block,
            score3_block=self._format_doc_block(
                by_score.get(3, []), self._evidence_chars(3)
            ),
            score2_block=self._format_doc_block(
                by_score.get(2, []), self._evidence_chars(2)
            ),
            score1_block=self._format_doc_block(
                by_score.get(1, []), self._evidence_chars(1)
            ),
            score0_block=self._format_doc_block(
                by_score.get(0, []), self._evidence_chars(0)
            ),
            k=self.k,
        )

        usage: dict[str, Any] = {
            "llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "estimated_usd": 0.0,
        }
        results: list[tuple[int, str]] = []
        with ThreadPoolExecutor(max_workers=min(self.num_threads, self.k)) as ex:
            futures = {
                ex.submit(self._generate_one_passage, user_prompt, i, round_num): i
                for i in range(self.k)
            }
            for fut in as_completed(futures):
                i = futures[fut]
                text, in_tok, out_tok, usd = fut.result()
                results.append((i, text))
                usage["llm_calls"] += 1
                usage["input_tokens"] += in_tok
                usage["output_tokens"] += out_tok
                usage["estimated_usd"] += usd

        results.sort(key=lambda t: t[0])
        passages = [t for _, t in results if t]

        expanded, expansion_meta = build_mugi_query(q0, passages, alpha=self.alpha)
        meta = {
            "mode": "feedback_conditioned",
            "k": self.k,
            "alpha": self.alpha,
            "expansion": expansion_meta,
            "usage": usage,
        }
        return expanded, passages, meta
