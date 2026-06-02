"""Run ADORE on a single query and print a trace summary.

Usage:
    python scripts/run_single.py --benchmark dl19 \
        --qid 1037798 --query "what is the role of vitamin d in calcium absorption"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import build_agent, load_config, resolve_benchmark, setup_logging  # type: ignore
from src.agent import persist_trace  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ADORE on a single query.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--benchmark", default=None,
                   help="Registry key (e.g. dl19) or full key (msmarco-v1-passage.trecdl2019).")
    p.add_argument("--qid", required=True, help="Query ID used in TREC output.")
    p.add_argument("--query", required=True, help="Original query text.")
    p.add_argument("--output-dir", default="outputs/dev", help="Directory for the trace JSON.")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = load_config(args.config)
    entry = resolve_benchmark(cfg, benchmark=args.benchmark)
    agent = build_agent(cfg, entry)

    print(f"\n=== ADORE (benchmark={entry.key}) | qid={args.qid} ===")
    print(f"Query: {args.query}\n")

    hist = agent.run(args.qid, args.query)

    out_dir = Path(args.output_dir)
    trace_path = out_dir / f"{args.qid}.trace.json"
    persist_trace(hist, trace_path)
    print(f"Trace -> {trace_path}")

    print("\n--- Per-round summary ---")
    for r in hist.rounds:
        scores = {0: 0, 1: 0, 2: 0, 3: 0}
        for jr in r.judge_results.values():
            scores[jr.score if jr.score is not None else 0] += 1
        print(
            f"  round {r.round_idx}: retrieved={len(r.retrieved_doc_ids)} "
            f"new_top10={len(r.new_doc_ids)} dup={r.duplicate_count} "
            f"scores={scores} pseudo_refs={len(r.pseudo_refs)}"
        )

    print(f"\nTermination: {hist.termination_reason}")
    print(f"Usage: {json.dumps(hist.usage, default=str)}")

    run_tag = cfg.get("eval", {}).get("run_tag", "adore")
    print("\n--- Final ranking (top 10, BM25 from accumulated query) ---")
    for rank, (doc_id, bm25_score) in enumerate(hist.final_ranking[:10], start=1):
        print(f"  {args.qid} Q0 {doc_id} {rank} {bm25_score:.4f} {run_tag}")


if __name__ == "__main__":
    main()
