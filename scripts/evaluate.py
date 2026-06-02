"""Evaluate an ADORE TREC run file with pyserini trec_eval.

Benchmark, qrels, and default metrics are resolved from dataset_registry.yaml.
With --compare, single-shot MuGI (round-1 only) and plain BM25 baselines are
also projected from the saved traces for a side-by-side comparison.

Usage:
    python scripts/evaluate.py --benchmark dl19
    python scripts/evaluate.py --benchmark dl19 --compare
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from _common import (  # type: ignore
    format_run_output_path,
    format_trace_output_dir,
    load_config,
    resolve_benchmark,
    setup_logging,
)
from src.registry import resolve_qrels_path  # noqa: E402

logger = logging.getLogger("evaluate")

_METRIC_LINE_RE = re.compile(r"^(\S+)\s+all\s+([\d.]+)\s*$")


def _run_trec_eval(qrels: str, run_file: str, metrics: list[str]) -> dict[str, float]:
    cmd = [sys.executable, "-m", "pyserini.eval.trec_eval"]
    for m in metrics:
        cmd.extend(["-m", m])
    cmd.extend([qrels, run_file])
    logger.info("trec_eval: %s", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(
            f"trec_eval failed (exit {res.returncode}):\n{res.stderr or res.stdout}"
        )
    parsed: dict[str, float] = {}
    for line in (res.stdout or "").splitlines():
        m = _METRIC_LINE_RE.match(line.strip())
        if m:
            parsed[m.group(1)] = float(m.group(2))
    return parsed


def _project_mugi_r1_run(trace_dir: Path, run_tag: str, top_k: int) -> str:
    """Project round-1-only MuGI run from traces (baseline comparison)."""
    out_path = trace_dir.parent / f"{trace_dir.name}.mugi_r1.run"
    n_lines = 0
    with out_path.open("w", encoding="utf-8") as f:
        for trace_file in sorted(trace_dir.glob("*.trace.json")):
            with trace_file.open("r", encoding="utf-8") as g:
                data = json.load(g)
            rounds = data.get("rounds", [])
            if not rounds:
                continue
            r1 = rounds[0]
            scores: dict[str, int] = {}
            bm25s: dict[str, float] = {}
            for d, s in (r1.get("judge_scores") or {}).items():
                scores[d] = int(s)
            for d, b in (r1.get("bm25_scores") or {}).items():
                bm25s[d] = float(b)
            qid = data["query_id"]
            ranked = sorted(scores, key=lambda d: (scores[d], bm25s.get(d, 0.0)), reverse=True)
            for rank, d in enumerate(ranked[:top_k], start=1):
                sc = float(scores[d]) * 1000.0 + bm25s.get(d, 0.0)
                f.write(f"{qid} Q0 {d} {rank} {sc:.4f} {run_tag}_r1\n")
                n_lines += 1
    logger.info("Wrote %d lines -> %s", n_lines, out_path)
    return str(out_path)


def _project_bm25_only_run(trace_dir: Path, run_tag: str, top_k: int) -> str:
    """Project plain BM25 (round-1 MuGI expanded query, no judging) from traces."""
    out_path = trace_dir.parent / f"{trace_dir.name}.bm25_only.run"
    n_lines = 0
    with out_path.open("w", encoding="utf-8") as f:
        for trace_file in sorted(trace_dir.glob("*.trace.json")):
            with trace_file.open("r", encoding="utf-8") as g:
                data = json.load(g)
            rounds = data.get("rounds", [])
            if not rounds:
                continue
            r1 = rounds[0]
            bm25s = r1.get("bm25_scores") or {}
            ranked = sorted(bm25s.items(), key=lambda kv: kv[1], reverse=True)
            qid = data["query_id"]
            for rank, (d, bm) in enumerate(ranked[:top_k], start=1):
                f.write(f"{qid} Q0 {d} {rank} {bm:.4f} {run_tag}_bm25\n")
                n_lines += 1
    logger.info("Wrote %d lines -> %s", n_lines, out_path)
    return str(out_path)


def _write_eval_json(
    entry: Any, metrics: list[str], results: dict[str, dict[str, float]]
) -> None:
    out_path = Path("outputs/eval_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"benchmark": entry.to_dict(), "metrics": metrics, "results": results},
            f, indent=2,
        )
    print(f"\nMetrics -> {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate an ADORE TREC run.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--benchmark", default=None, help="Registry key or alias.")
    p.add_argument("--metrics", nargs="+", default=None,
                   help="trec_eval -m args. Defaults to registry entry metrics.")
    p.add_argument("--compare", action="store_true",
                   help="Also evaluate single-shot MuGI and BM25 baselines from traces.")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    cfg = load_config(args.config)
    eval_cfg = cfg.get("eval", {})

    entry = resolve_benchmark(cfg, benchmark=args.benchmark)
    run_output = format_run_output_path(cfg, entry.key)
    qrels_path = resolve_qrels_path(
        entry, cache_dir=eval_cfg.get("qrels_cache_dir", ".cache/qrels")
    )

    metrics = args.metrics or eval_cfg.get("metrics") or entry.eval_metrics
    if not metrics:
        metrics = ["ndcg_cut.10", "recall.1000"]

    print(f"Benchmark : {entry.name} ({entry.key})")
    print(f"Index     : {entry.index_name}  BM25(k1={entry.bm25_k1}, b={entry.bm25_b})")
    print(f"Metrics   : {metrics}\n")

    results: dict[str, dict[str, float]] = {}

    if not Path(run_output).exists():
        raise SystemExit(f"Run file not found: {run_output}\nRun `python scripts/run_eval.py` first.")

    results["adore"] = _run_trec_eval(qrels_path, run_output, metrics)
    print("=== ADORE (accumulated pseudo-passages) ===")
    for k, v in results["adore"].items():
        print(f"  {k}: {v:.4f}")

    if args.compare:
        trace_dir = format_trace_output_dir(cfg, entry.key)
        run_tag = eval_cfg.get("run_tag", "adore")
        top_k = int(eval_cfg.get("output_top_k", 1000))

        mugi_r1_run = _project_mugi_r1_run(trace_dir, run_tag, top_k)
        bm25_run = _project_bm25_only_run(trace_dir, run_tag, top_k)

        results["mugi_r1"] = _run_trec_eval(qrels_path, mugi_r1_run, metrics)
        results["bm25_r1"] = _run_trec_eval(qrels_path, bm25_run, metrics)

        print("\n=== Single-shot MuGI (round 1 only, judge-ranked) ===")
        for k, v in results["mugi_r1"].items():
            print(f"  {k}: {v:.4f}")

        print("\n=== BM25 (round 1 MuGI query, no judge reranking) ===")
        for k, v in results["bm25_r1"].items():
            print(f"  {k}: {v:.4f}")

        print("\n--- Summary ---")
        for metric in metrics:
            adore_v = results["adore"].get(metric, 0)
            mugi_v = results["mugi_r1"].get(metric, 0)
            bm25_v = results["bm25_r1"].get(metric, 0)
            print(
                f"  {metric}: adore={adore_v:.4f}  mugi_r1={mugi_v:.4f} "
                f"(Δ={adore_v - mugi_v:+.4f})  bm25={bm25_v:.4f}"
            )

    _write_eval_json(entry, metrics, results)


if __name__ == "__main__":
    main()
