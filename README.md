# ADORE: Iterative Query Reformulation with Retrieval-Grounded Relevance Feedback


**ADORE** (**AD**apt, **O**bserve, **R**elevance **E**valuate) is an iterative framework that turns retrieval outcomes into feedback for the next reformulation. At each round, an LLM generates pseudo-passages, a retriever exposes the corpus response, and a relevance assessor evaluates retrieved documents against the original query. These judgments identify what to reinforce, what remains undercovered, and what to suppress — grounding each reformulation in what the corpus actually contains rather than what the model imagines it might.

---

## Code structure

```
adore/
├── src/
│   ├── agent.py            # Iterative loop: reformulate → search → evaluate
│   ├── schemas.py          # Document, JudgeResult, Round, SearchHistory dataclasses
│   ├── query_expansion.py  # Alpha-repetition query construction for BM25
│   ├── ranking.py          # TREC run file writer (final BM25 ranking)
│   ├── llm_client.py       # OpenAI wrapper with disk caching and retries
│   ├── registry.py         # Benchmark registry loader (benchmarks.yaml)
│   └── tools/
│       ├── searcher.py     # Pyserini BM25 wrapper
│       ├── judge.py        # UMBRELA relevance judge (parallel, cached)
│       └── reformulator.py # Zero-shot (r1) + feedback-conditioned (r2+) reformulation
├── scripts/
│   ├── run_all.sh          # End-to-end run over all benchmarks
│   ├── run_single.py       # Single-query runner (development / debugging)
│   ├── run_eval.py         # Full benchmark runner (parallel, resume-friendly)
│   └── evaluate.py         # trec_eval + baseline comparison
├── prompts/
│   ├── qrel_zeroshot_bing.yaml                 # Relevance judge template (UMBRELA)
│   └── feedback_conditioned_reformulator.yaml  # Feedback-conditioned reformulator prompt
├── config.yaml
└── benchmarks.yaml
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Requirements:** Java 21+ (for Pyserini/Lucene). Pre-built Pyserini indexes auto-download on first use.

```bash
export OPENAI_API_KEY=sk-...
```

For OpenRouter or other OpenAI-compatible endpoints, set `llm.base_url` in `config.yaml`.

---

## Quick start

**Single query (development):**

```bash
python scripts/run_single.py \
  --benchmark dl19 \
  --qid 1037798 \
  --query "what is the role of vitamin d in calcium absorption"
```

**Full benchmark:**

```bash
python scripts/run_eval.py --benchmark dl19 --num-threads 4
```

**Evaluate (with baseline comparison):**

```bash
python scripts/evaluate.py --benchmark dl19 --compare
```

`--compare` projects zero-shot (round 1 only) and plain BM25 baselines directly from the saved traces — no extra LLM cost.

**Run over all benchmarks:**

```bash
bash scripts/run_all.sh
```

---

## Supported benchmarks

The benchmark registry (`benchmarks.yaml`) covers the following evaluation sets used in the paper:

| Group | Alias | Full key |
|---|---|---|
| TREC DL | `dl19` | `msmarco-v1-passage.trecdl2019` |
| TREC DL | `dl20` | `msmarco-v1-passage.trecdl2020` |
| TREC DL | `dl-hard` | `dl-hard` |
| BEIR | `scifact` | `beir-v1.0.0-scifact` |
| BEIR | `trec-covid` | `beir-v1.0.0-trec-covid` |
| BEIR | `fiqa` | `beir-v1.0.0-fiqa` |
| BEIR | `dbpedia-entity` | `beir-v1.0.0-dbpedia-entity` |
| BEIR | `trec-news` | `beir-v1.0.0-trec-news` |
| BRIGHT | `bright-biology` | `bright-biology` |
| BRIGHT | `bright-earth-science` | `bright-earth-science` |
| BRIGHT | `bright-economics` | `bright-economics` |
| BRIGHT | `bright-psychology` | `bright-psychology` |
| BRIGHT | `bright-robotics` | `bright-robotics` |
| BRIGHT | `bright-stackoverflow` | `bright-stackoverflow` |
| BRIGHT | `bright-sustainable-living` | `bright-sustainable-living` |

---

## Configuration

All settings live in `config.yaml`:

| Section | Key | Default | Description |
|---|---|---|---|
| `llm` | `reformulator_model` | `gpt-4.1` | LLM for pseudo-passage generation |
| `llm` | `judge_model` | `gpt-4.1` | LLM for relevance judging |
| `reformulator` | `k_pseudo_refs` | `5` | Pseudo-passages generated per round |
| `reformulator` | `alpha_repeat` | `5` | Query term repetition factor |
| `agent` | `max_rounds` | `5` | Maximum feedback rounds |
| `agent` | `evidence_scope` | `previous_round` | Evidence fed to reformulator (`all` / `previous_round`) |
| `searcher` | `retrieval_depth` | `1000` | BM25 documents retrieved per round |
| `searcher` | `judge_depth` | `10` | New top-10 documents judged per round |

---

## Outputs

| Path | Description |
|---|---|
| `outputs/runs/{benchmark}.run` | TREC-format ranking (final-round BM25 query) |
| `outputs/traces/{benchmark}/{qid}.trace.json` | Per-query trace: all rounds, pseudo-passages, judge scores |
| `outputs/eval_results.json` | `trec_eval` metrics |

Traces include the full iterative history — every round's pseudo-passages, BM25 scores, and judge scores — enabling post-hoc ablations and analysis.

---

## Precomputed runs & qrels

For reproducibility, `runs/` and `qrels/` ship precomputed TREC run files and relevance judgments for every benchmark reported in the paper, so headline numbers can be reproduced with `trec_eval` alone — no retrieval or LLM calls required.

```
runs/
├── TREC/{2019,2020,dlhard}/<method>/runs/
├── BEIR/{dbpedia-entity,fiqa,scifact,trec-covid,trec-news}/<method>/runs/
└── BRIGHT/{biology,earth-science,economics,psychology,robotics,stackoverflow,sustainable-living}/<method>/runs/

qrels/
├── TREC/{2019,2020,dlhard}.qrels
├── BEIR/{dbpedia-entity,fiqa,scifact,trec-covid,trec-news}.qrels
└── BRIGHT/{biology,earth-science,economics,psychology,robotics,stackoverflow,sustainable-living}.qrels
```

**Note:** every run file is truncated to the top-10 documents per query (17MB total across all 204 files, down from 1.4GB). This is sufficient to reproduce every nDCG@10 number reported in the paper — `trec_eval -m ndcg_cut.10` only reads the top-10 ranked documents per query — but **not** sufficient for deeper metrics (`recall.100`, `recall.1000`, `map`), which require the full ranked list and aren't reproducible from these files.

**Evaluating nDCG@10** — all runs are scored the same way, pointing `trec_eval` at the matching qrels file:

```bash
# BM25 run, any method/benchmark, e.g. ADORE on TREC DL 2020:
python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 \
  qrels/TREC/2020.qrels \
  runs/TREC/2020/adore/runs/bm25_run.txt

# ThinkQE on BEIR/fiqa:
python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 \
  qrels/BEIR/fiqa.qrels \
  runs/BEIR/fiqa/thinkqe/runs/bm25_run.txt

# Dense retrieval (ADORE + BGE) on TREC DL-Hard:
python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 \
  qrels/TREC/dlhard.qrels \
  runs/TREC/dlhard/adore/runs/bge_run.txt

# Dense retrieval (ADORE + Contriever) on BEIR/trec-covid:
python -m pyserini.eval.trec_eval -c -m ndcg_cut.10 \
  qrels/BEIR/trec-covid.qrels \
  runs/BEIR/trec-covid/adore/runs/contriever_run.txt
```

Swap `-m ndcg_cut.10` for any other `trec_eval` measure (`map`, `recall.100`, `recall.1000`, ...) as needed.

---

## Caching

- LLM calls cached in `.cache/llm` (keyed by model + prompt + temperature).
- BM25 calls cached in `.cache/bm25`.
- Qrels materialised from Pyserini cached in `.cache/qrels`.
- The batch runner skips queries with existing trace files (resume support).

Reruns against the cache are free and produce identical results.

---

## Prompts

| File | Role |
|---|---|
| `prompts/qrel_zeroshot_bing.yaml` | UMBRELA relevance judge template (0–3 graded scale) |
| `prompts/feedback_conditioned_reformulator.yaml` | Feedback-conditioned reformulator prompt (rounds 2+) |

The round-1 zero-shot prompt is loaded automatically at runtime.

