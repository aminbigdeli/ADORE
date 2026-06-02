"""TREC run file writer.

The final ranking comes from the accumulated-query BM25 retrieval performed
at the end of the ADORE loop (SearchHistory.final_ranking). Documents are
sorted by BM25 score descending — no judge-based reranking.
"""
from __future__ import annotations

from pathlib import Path

from .schemas import SearchHistory


def write_trec_run(
    histories: list[SearchHistory],
    path: str | Path,
    run_tag: str = "adore",
    top_k: int = 1000,
) -> int:
    """Write all per-query final rankings to a TREC run file. Returns line count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_lines = 0
    with path.open("w", encoding="utf-8") as f:
        for h in histories:
            ranked = h.final_ranking[:top_k]
            if not ranked:
                continue
            for rank, (doc_id, bm25_score) in enumerate(ranked, start=1):
                f.write(f"{h.query_id} Q0 {doc_id} {rank} {bm25_score:.4f} {run_tag}\n")
                n_lines += 1
    return n_lines
