"""Batch benchmark runner for ADORE.

Processes all queries in a benchmark, writes per-query trace JSONs, and
produces a TREC run file from the final accumulated-query BM25 rankings.

Resume support: queries with an existing trace file are skipped unless
--no-resume is passed.

Usage:
    python scripts/run_eval.py --benchmark dl19 --num-threads 4
"""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from _common import (  # type: ignore
    build_agent,
    format_run_output_path,
    format_trace_output_dir,
    load_benchmark_queries,
    load_config,
    load_queries_tsv,
    resolve_benchmark,
    setup_logging,
)
from src.agent import ADOREAgent, persist_trace  # noqa: E402
from src.ranking import write_trec_run  # noqa: E402
from src.schemas import SearchHistory  # noqa: E402

logger = logging.getLogger("run_eval")


def _trace_path(trace_dir: Path, qid: str) -> Path:
    return trace_dir / f"{qid}.trace.json"


def _load_trace(path: Path) -> SearchHistory | None:
    """Reconstruct a SearchHistory from an existing trace for resume/run-file rebuild."""
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    hist = SearchHistory(
        query_id=data["query_id"],
        original_query=data["original_query"],
    )
    hist.termination_reason = data.get("termination_reason")
    hist.final_ranking = [
        (doc_id, 0.0) for doc_id in data.get("final_ranking_top10", [])
    ]
    return hist


def _process_one(
    agent: ADOREAgent,
    qid: str,
    query: str,
    trace_dir: Path,
    resume: bool,
) -> SearchHistory:
    trace_path = _trace_path(trace_dir, qid)
    if resume and trace_path.exists():
        existing = _load_trace(trace_path)
        if existing is not None and existing.final_ranking:
            return existing
    try:
        hist = agent.run(qid, query)
    except Exception as e:
        logger.exception("Agent crashed on qid=%s: %s", qid, e)
        hist = SearchHistory(query_id=qid, original_query=query)
        hist.termination_reason = f"error: {e}"
    persist_trace(hist, trace_path)
    return hist


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ADORE over a full benchmark.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--benchmark", default=None,
                   help="Registry key or alias (e.g. dl19, scifact).")
    p.add_argument("--num-threads", type=int, default=None,
                   help="Override eval.parallelism from config.")
    p.add_argument("--num-queries", type=int, default=None,
                   help="Cap for quick smoke tests.")
    p.add_argument("--no-resume", action="store_true",
                   help="Re-run all queries even if trace files exist.")
    p.add_argument("--queries-tsv", default=None, metavar="PATH",
                   help="TSV with qid/query_text columns (uses --benchmark for index only).")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = load_config(args.config)

    if args.num_threads is not None:
        cfg.setdefault("eval", {})["parallelism"] = args.num_threads
    parallelism = int(cfg.get("eval", {}).get("parallelism", 4))

    entry = resolve_benchmark(cfg, benchmark=args.benchmark)

    if args.queries_tsv:
        queries = load_queries_tsv(args.queries_tsv)
        run_key = entry.key
        logger.info("Loaded %d queries from TSV %s", len(queries), args.queries_tsv)
    else:
        queries = load_benchmark_queries(cfg, entry)
        run_key = entry.key
        logger.info("Loaded %d queries for benchmark=%s", len(queries), entry.key)

    if args.num_queries is not None:
        queries = queries[: args.num_queries]

    run_output = format_run_output_path(cfg, run_key)
    trace_dir = format_trace_output_dir(cfg, run_key)
    trace_dir.mkdir(parents=True, exist_ok=True)
    Path(run_output).parent.mkdir(parents=True, exist_ok=True)

    agent = build_agent(cfg, entry)
    hist_by_qid: dict[str, SearchHistory] = {}

    if parallelism <= 1:
        for qid, q in tqdm(queries, desc="queries"):
            hist_by_qid[qid] = _process_one(
                agent, qid, q, trace_dir, resume=not args.no_resume
            )
    else:
        with ThreadPoolExecutor(max_workers=parallelism) as ex:
            futures = {
                ex.submit(_process_one, agent, qid, q, trace_dir, not args.no_resume): (qid, q)
                for qid, q in queries
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="queries"):
                qid, q = futures[fut]
                try:
                    hist_by_qid[qid] = fut.result()
                except Exception as e:
                    logger.exception("Thread failed on qid=%s: %s", qid, e)
                    hist = SearchHistory(query_id=qid, original_query=q)
                    hist.termination_reason = f"error: {e}"
                    hist_by_qid[qid] = hist

    histories = [hist_by_qid[qid] for qid, _ in queries]
    eval_cfg = cfg.get("eval", {})
    run_tag = eval_cfg.get("run_tag", "adore")
    top_k = int(eval_cfg.get("output_top_k", 1000))

    n_lines = write_trec_run(histories, run_output, run_tag=run_tag, top_k=top_k)
    logger.info("Wrote %d lines -> %s", n_lines, run_output)
    print(f"\nRun file: {run_output}")
    print(f"Traces:   {trace_dir}/")


if __name__ == "__main__":
    main()
