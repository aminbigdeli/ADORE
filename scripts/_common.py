"""Shared CLI helpers: load config, build agent, resolve benchmarks."""
from __future__ import annotations

import csv
import logging
import os
import re
import sys
from io import StringIO
from pathlib import Path
from typing import Any

import yaml

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.agent import ADOREAgent  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.registry import (  # noqa: E402
    BenchmarkEntry,
    Registry,
    load_pyserini_topics,
    resolve_qrels_path,
)
from src.tools.judge import Judge  # noqa: E402
from src.tools.reformulator import Reformulator  # noqa: E402
from src.tools.searcher import Searcher  # noqa: E402


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise SystemExit(f"Config at {path} is not a YAML mapping.")
    return cfg


def _umbrela_template_path(cfg: dict[str, Any]) -> str:
    judge_cfg = cfg.get("judge") or {}
    template = judge_cfg.get("template", "prompts/qrel_zeroshot_bing.yaml")
    p = Path(template)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    if not p.exists():
        raise SystemExit(
            f"Relevance judge template not found at {p}. "
            "Check judge.template in config.yaml."
        )
    return str(p)


def load_registry(cfg: dict[str, Any]) -> Registry:
    reg_cfg = cfg.get("registry") or {}
    path_str = reg_cfg.get("dataset_registry_path") or "dataset_registry.yaml"
    p = Path(path_str)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    return Registry(p)


def resolve_benchmark(cfg: dict[str, Any], benchmark: str | None = None) -> BenchmarkEntry:
    bm = benchmark or cfg.get("eval", {}).get("benchmark")
    if not bm:
        raise SystemExit("No benchmark specified (use --benchmark or eval.benchmark in config).")
    registry = load_registry(cfg)
    if not registry.has(bm):
        raise SystemExit(
            f"Unknown benchmark '{bm}'. Available keys: {sorted(registry.keys())}"
        )
    return registry.get(bm)


def _searcher_settings(
    cfg: dict[str, Any], entry: BenchmarkEntry
) -> tuple[str, bool, float, float]:
    s = cfg.get("searcher", {}) or {}
    index_override = s.get("index_path_override")
    if index_override:
        index_path, prebuilt = str(index_override), False
    else:
        index_path, prebuilt = entry.index_name, entry.is_prebuilt
    bm25_k1 = float(s.get("bm25_k1_override") or entry.bm25_k1)
    bm25_b = float(s.get("bm25_b_override") or entry.bm25_b)
    return index_path, prebuilt, bm25_k1, bm25_b


def build_agent(cfg: dict[str, Any], entry: BenchmarkEntry) -> ADOREAgent:
    llm_cfg = cfg["llm"]
    search_cfg = cfg.get("searcher", {}) or {}
    ref_cfg = cfg.get("reformulator", {}) or {}
    agent_cfg = cfg.get("agent", {}) or {}

    api_key = os.environ.get(llm_cfg.get("api_key_env", "OPENAI_API_KEY"))
    if not api_key:
        raise SystemExit(
            f"Env var {llm_cfg.get('api_key_env', 'OPENAI_API_KEY')} is not set."
        )

    llm = LLMClient(
        api_key=api_key,
        base_url=llm_cfg.get("base_url"),
        cache_dir=llm_cfg.get("cache_dir", ".cache/llm"),
        max_retries=int(llm_cfg.get("max_retries", 3)),
    )

    index_path, prebuilt, bm25_k1, bm25_b = _searcher_settings(cfg, entry)
    logging.getLogger("build_agent").info(
        "Index=%s prebuilt=%s BM25(k1=%.3f, b=%.3f) benchmark=%s",
        index_path, prebuilt, bm25_k1, bm25_b, entry.key,
    )
    searcher = Searcher(
        index_path=index_path,
        prebuilt=prebuilt,
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
        top_k=int(search_cfg.get("retrieval_depth", 1000)),
        snippet_max_tokens=int(search_cfg.get("snippet_max_tokens", 500)),
        cache_dir=search_cfg.get("cache_dir", ".cache/bm25"),
    )

    judge = Judge(
        llm=llm,
        model=llm_cfg["judge_model"],
        umbrela_template_path=_umbrela_template_path(cfg),
        temperature=float(llm_cfg.get("judge_temperature", 0.0)),
        max_tokens=int(llm_cfg.get("judge_max_tokens", 256)),
        num_threads=int(llm_cfg.get("num_threads", 4)),
    )

    iter_yaml = ref_cfg.get("iter_prompt_yaml")
    if iter_yaml and not Path(str(iter_yaml)).is_absolute():
        iter_yaml = _REPO_ROOT / iter_yaml

    reformulator = Reformulator(
        llm=llm,
        model=llm_cfg["reformulator_model"],
        k_pseudo_refs=int(ref_cfg.get("k_pseudo_refs", 5)),
        alpha=int(ref_cfg.get("alpha_repeat", 5)),
        temperature=float(llm_cfg.get("reformulator_temperature", 1.0)),
        max_tokens=int(llm_cfg.get("reformulator_max_tokens", 128)),
        round1_temperature=float(ref_cfg.get("round1_temperature", 1.0)),
        round1_max_tokens=int(ref_cfg.get("round1_max_tokens", 128)),
        num_threads=int(llm_cfg.get("num_threads", 4)),
        iter_prompt_yaml=iter_yaml,
        evidence_max_chars=ref_cfg.get("max_chars"),
        api_key=api_key,
        base_url=llm_cfg.get("base_url"),
    )

    return ADOREAgent(
        searcher=searcher,
        judge=judge,
        reformulator=reformulator,
        max_rounds=int(agent_cfg.get("max_rounds", 5)),
        judge_depth=int(search_cfg.get("judge_depth", 10)),
        termination_all_score_3=bool(agent_cfg.get("termination_all_score_3", True)),
        termination_coverage_saturation=bool(
            agent_cfg.get("termination_coverage_saturation", True)
        ),
        saturation_min_new_docs=int(agent_cfg.get("saturation_min_new_docs", 1)),
        saturation_consecutive_rounds=int(agent_cfg.get("saturation_consecutive_rounds", 2)),
        evidence_scope=str(agent_cfg.get("evidence_scope", "previous_round")),
    )


def load_benchmark_queries(
    cfg: dict[str, Any], entry: BenchmarkEntry
) -> list[tuple[str, str]]:
    if entry.queries_path is not None:
        return load_queries_tsv(entry.queries_path)
    return load_pyserini_topics(entry.topics_name)


def resolve_benchmark_qrels(cfg: dict[str, Any], entry: BenchmarkEntry) -> str:
    cache_dir = (cfg.get("eval") or {}).get("qrels_cache_dir", ".cache/qrels")
    return resolve_qrels_path(entry, cache_dir=cache_dir)


def format_run_output_path(cfg: dict[str, Any], benchmark: str) -> str:
    eval_cfg = cfg.get("eval", {}) or {}
    tpl = eval_cfg.get("run_output", "outputs/runs/{benchmark}.run")
    return tpl.format(benchmark=benchmark)


def format_trace_output_dir(cfg: dict[str, Any], benchmark: str) -> Path:
    eval_cfg = cfg.get("eval", {}) or {}
    tpl = eval_cfg.get("trace_output_dir", "outputs/traces/{benchmark}")
    p = Path(tpl.format(benchmark=benchmark))
    if not p.is_absolute():
        p = _REPO_ROOT / p
    return p


def load_queries_tsv(path: str | Path) -> list[tuple[str, str]]:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Queries TSV not found: {path}")
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        return []

    first_line = next(
        (l.strip() for l in raw.splitlines() if l.strip() and not l.strip().startswith("#")),
        "",
    )
    if not first_line:
        return []

    cells = first_line.split("\t")
    id_names = ("qid", "query_id", "topic_id")
    text_names = ("query_text", "query", "title", "text")

    def _norm(s: str) -> str:
        return s.strip().lower().lstrip("\ufeff")

    if len(cells) >= 2 and _norm(cells[0]) in id_names and _norm(cells[1]) in text_names:
        reader = csv.DictReader(StringIO(raw), delimiter="\t")
        out: list[tuple[str, str]] = []
        for row in reader:
            if not row:
                continue
            keys = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            qid = next((keys[k] for k in id_names if k in keys and keys[k]), "")
            qtext = next((keys[k] for k in text_names if k in keys and keys[k]), "")
            if qid and qtext:
                out.append((qid, qtext))
        return out

    out2: list[tuple[str, str]] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        qid, sep, rest = s.partition("\t")
        if sep and qid.strip() and rest.strip():
            out2.append((qid.strip(), rest.strip()))
    return out2
