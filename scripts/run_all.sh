#!/usr/bin/env bash
# End-to-end ADORE evaluation over all benchmarks.
#
# Usage:
#   bash scripts/run_all.sh                        # all benchmarks, default threads
#   bash scripts/run_all.sh --threads 8            # override parallelism
#   bash scripts/run_all.sh --config my_config.yaml
#   bash scripts/run_all.sh --benchmarks "dl19 dl20 scifact"  # subset
#
# Each benchmark is run sequentially; queries within a benchmark run in
# parallel (controlled by --threads / eval.parallelism in config.yaml).
# Completed queries are skipped on re-runs (resume support).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# --------------------------------------------------------------------------
# Defaults
# --------------------------------------------------------------------------
CONFIG="config.yaml"
THREADS=""
LOG_LEVEL="INFO"

# TREC Deep Learning
TREC_BENCHMARKS=(
    dl19
    dl20
    dl-hard
)

# BEIR
BEIR_BENCHMARKS=(
    scifact
    trec-covid
    fiqa
    dbpedia-entity
    trec-news
)

# BRIGHT
BRIGHT_BENCHMARKS=(
    bright-biology
    bright-earth-science
    bright-economics
    bright-psychology
    bright-robotics
    bright-stackoverflow
    bright-sustainable-living
)

ALL_BENCHMARKS=("${TREC_BENCHMARKS[@]}" "${BEIR_BENCHMARKS[@]}" "${BRIGHT_BENCHMARKS[@]}")
SELECTED_BENCHMARKS=()

# --------------------------------------------------------------------------
# Argument parsing
# --------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)    CONFIG="$2";        shift 2 ;;
        --threads)   THREADS="$2";       shift 2 ;;
        --log-level) LOG_LEVEL="$2";     shift 2 ;;
        --benchmarks)
            IFS=' ' read -r -a SELECTED_BENCHMARKS <<< "$2"
            shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

BENCHMARKS=("${SELECTED_BENCHMARKS[@]:-${ALL_BENCHMARKS[@]}}")
THREAD_ARG="${THREADS:+--num-threads $THREADS}"

# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------
TOTAL=${#BENCHMARKS[@]}
PASSED=0
FAILED=0
FAILED_LIST=()

echo "========================================================"
echo "  ADORE — end-to-end evaluation"
echo "  config   : $CONFIG"
echo "  benchmarks: $TOTAL"
echo "  threads  : ${THREADS:-from config}"
echo "========================================================"
echo ""

for BENCH in "${BENCHMARKS[@]}"; do
    echo "--------------------------------------------------------"
    echo "  [$((PASSED + FAILED + 1))/$TOTAL] $BENCH"
    echo "--------------------------------------------------------"

    # Run the benchmark
    if python scripts/run_eval.py \
            --config "$CONFIG" \
            --benchmark "$BENCH" \
            $THREAD_ARG \
            --log-level "$LOG_LEVEL"; then

        # Evaluate immediately after
        if python scripts/evaluate.py \
                --config "$CONFIG" \
                --benchmark "$BENCH" \
                --compare \
                --log-level "$LOG_LEVEL"; then
            PASSED=$((PASSED + 1))
            echo "  [OK] $BENCH"
        else
            echo "  [WARN] $BENCH — evaluation step failed (run file may still be valid)"
            PASSED=$((PASSED + 1))
        fi
    else
        FAILED=$((FAILED + 1))
        FAILED_LIST+=("$BENCH")
        echo "  [FAIL] $BENCH"
    fi
    echo ""
done

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
echo "========================================================"
echo "  Done: $PASSED passed, $FAILED failed"
if [[ ${#FAILED_LIST[@]} -gt 0 ]]; then
    echo "  Failed benchmarks:"
    for B in "${FAILED_LIST[@]}"; do
        echo "    - $B"
    done
fi
echo "  Run files  -> outputs/runs/"
echo "  Traces     -> outputs/traces/"
echo "  Metrics    -> outputs/eval_results.json"
echo "========================================================"
