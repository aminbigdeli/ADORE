#!/usr/bin/env python3
"""One-time cleanup: truncate every TREC run file under runs/ to at most the
top-10 documents per qid (ranked by score, descending), re-numbering rank
1..N. Safe for nDCG@10 reproduction (all runs are re-scored with `trec_eval
-m ndcg_cut.10`, which only reads the top-10 lines per qid); NOT safe for
deeper metrics like recall.100/recall.1000/map, which this repo does not
ship precomputed metrics for anyway.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

RUNS_ROOT = Path(__file__).resolve().parent.parent / "runs"
TOP_K = 10


def truncate_file(path: Path) -> tuple[int, int, int, int]:
    """Returns (lines_before, qids_before, lines_after, qids_after)."""
    by_qid: dict[str, list[tuple[str, str, float, str]]] = defaultdict(list)
    order: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, q0, docid, rank, score, tag = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
            if qid not in by_qid:
                order.append(qid)
            by_qid[qid].append((docid, tag, float(score), q0))

    lines_before = sum(len(v) for v in by_qid.values())
    qids_before = len(by_qid)

    out_lines = []
    for qid in order:
        docs = by_qid[qid]
        docs.sort(key=lambda x: x[2], reverse=True)
        for rank, (docid, tag, score, q0) in enumerate(docs[:TOP_K], start=1):
            out_lines.append(f"{qid} {q0} {docid} {rank} {score:g} {tag}\n")

    with path.open("w", encoding="utf-8") as f:
        f.writelines(out_lines)

    lines_after = len(out_lines)
    qids_after = len(order)
    return lines_before, qids_before, lines_after, qids_after


def main() -> None:
    files = sorted(RUNS_ROOT.rglob("*.txt"))
    print(f"Found {len(files)} run files under {RUNS_ROOT}")

    total_before = total_after = 0
    mismatches = []
    for f in files:
        lb, qb, la, qa = truncate_file(f)
        total_before += lb
        total_after += la
        if qb != qa:
            mismatches.append((str(f), qb, qa))
        if la > qa * TOP_K:
            mismatches.append((str(f), "too many lines after truncation", la, qa))

    print(f"Total lines: {total_before} -> {total_after}")
    if mismatches:
        print("MISMATCHES (qid count changed or truncation failed):", file=sys.stderr)
        for m in mismatches:
            print(" ", m, file=sys.stderr)
        sys.exit(1)
    else:
        print("OK: qid count preserved in every file; every qid now has <= 10 lines.")


if __name__ == "__main__":
    main()
