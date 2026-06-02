"""MuGI alpha-repetition query construction.

This file replicates the formula from
`querygym/methods/mugi.py:MuGI.reformulate` so that single-shot MuGI on TREC DL
matches QueryGym's leaderboard within rounding (see spec §11 step 4).

QueryGym uses CHARACTER lengths (not tokens) and an integer floor division:

    repetition_times = max(1, (docs_len // query_len) // adaptive_times)
    enhanced_query   = (query + ' ') * repetition_times + all_pseudo_docs

`adaptive_times` is the spec's `alpha`. The spec defaults to 5; QueryGym's
internal default is 6. Default here is taken from config (5).
"""
from __future__ import annotations


def build_mugi_query(
    q0: str, pseudo_refs: list[str], alpha: int = 5
) -> tuple[str, dict]:
    """Build a BM25 query string by repeating `q0` to balance term frequencies
    against the much longer concatenated pseudo references.

    Returns
    -------
    (expanded_query, meta)
        `meta` carries the lengths and `repetition_times` for the trace.
    """
    q0 = q0.strip()
    all_pseudo_docs = " ".join(s.strip() for s in pseudo_refs if s and s.strip())

    query_len = len(q0)
    docs_len = len(all_pseudo_docs)

    if query_len > 0:
        repetition_times = max(1, (docs_len // query_len) // max(alpha, 1))
    else:
        repetition_times = 1

    expanded_query = (q0 + " ") * repetition_times + all_pseudo_docs

    meta = {
        "alpha": alpha,
        "query_chars": query_len,
        "docs_chars": docs_len,
        "repetition_times": repetition_times,
        "num_pseudo_refs": len(pseudo_refs),
    }
    return expanded_query, meta


def build_passage_count_query(
    q0: str, pseudo_refs: list[str]
) -> tuple[str, dict]:
    """Build a BM25 query by repeating q0 once per pseudo-ref, then appending all refs."""
    q0 = q0.strip()
    passages = [s.strip() for s in pseudo_refs if s and s.strip()]
    all_pseudo_docs = " ".join(passages)
    repetition_times = len(passages)

    if repetition_times == 0:
        expanded_query = q0
    else:
        expanded_query = (q0 + " ") * repetition_times + all_pseudo_docs

    return expanded_query, {
        "alpha": None,
        "query_chars": len(q0),
        "docs_chars": len(all_pseudo_docs),
        "repetition_times": repetition_times,
        "num_pseudo_refs": len(passages),
    }
