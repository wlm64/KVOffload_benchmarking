#!/usr/bin/env bash
# Run per-request kappa_crit(T) splits from split_prompts_by_kcrit.py.
#
#  H200: benchmark the *_memory.jsonl split.
#  B200: benchmark the *_compute.jsonl split.
#  Both: benchmark the identical unsplit *_beta_<first beta>.jsonl dataset as
#        the homogeneous (all-requests-on-this-GPU) baseline, once/run/rate.
#
# Usage:
#   bash bench_heterogeneous_by_kcrit.sh --gpu H200 --model qwen235b
#   bash bench_heterogeneous_by_kcrit.sh --gpu B200 --model llama70b
#   bash bench_heterogeneous_by_kcrit.sh --gpu H200 --skip-generate
#   bash bench_heterogeneous_by_kcrit.sh --gpu B200 --skip-model-check
#
# Before launching, start vllm serve with the SAME canonical model ID obtained
# from the generator's MODELS dictionary, e.g.:
#   vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507 ...
# If the server uses --served-model-name with a custom alias, set that alias to
# the canonical HF ID or use --skip-model-check after verifying it manually.

set -Eeuo pipefail

# =================== CONFIGURATION ====================
REQUEST_RATES=("inf")          # e.g. ("10" "25" "50")
DATASETS=("sharegpt" "mooncake")          # sharegpt, mooncake, narrativeqa, docfinqa
BETAS=( ".1" "1" "10")
RUNS=(1 2 3)

MODEL_KEY="qwen235b"           # must exist in generator MODELS
GPU_TIER=""                    # REQUIRED: --gpu H200 or --gpu B200
NUM_PROMPTS=5000               # rows sampled by prompt generator; each split may be smaller
OUTPUT_LEN=1
SEED=1
PEAK_COMPUTE_TFLOPS=2250     # B200 peak/reference rate used for routing
LLAMA_COMPUTE_EFFICIENCY=0.70 # Fraction of peak for LLaMA
QWEN_COMPUTE_EFFICIENCY=0.45  # Fraction of peak for Qwen
BANDWIDTH_GBPS=30            # B200 host->GPU bandwidth used for routing threshold
PROMPT_GENERATOR="./split_prompts_by_kcrit.py"
PROMPT_DIR="./synthetic_prompts"
LOG_ROOT="./logs2"
SERVER_BASE_URL="http://127.0.0.1:8000"
SCHEDULER_LOG_SRC="/home/ec2-user/test_scheduler_trace.log"
GENERATE_PROMPTS=1
CHECK_SERVER_MODEL=1
SAVE_DETAILED=1
# =====================================================

usage() {
    cat <<'EOF'
Usage: bash bench_heterogeneous_by_kcrit.sh --gpu H200|B200 [options]

Options:
  --gpu H200|B200       H200 runs memory split; B200 runs compute split (required)
  --model KEY           Generator model key, e.g. qwen235b, llama70b (default qwen235b)
  --server-url URL      vLLM API base URL (default http://127.0.0.1:8000)
  --skip-generate       Reuse existing JSONL splits instead of regenerating
  --skip-model-check    Do not verify the /v1/models server model ID
  --help                Show this message

Edit BETAS, DATASETS, REQUEST_RATES, RUNS, NUM_PROMPTS, and B200
hardware assumptions in the CONFIGURATION section above.

The generator is run with the selected model key; the vLLM benchmark --model
is looked up from the SAME generator's MODELS mapping to prevent mismatches.
EOF
}

while (($#)); do
    case "$1" in
        --gpu)
            [[ $# -ge 2 ]] || { echo "Missing --gpu argument" >&2; exit 2; }
            GPU_TIER="$2"; shift 2 ;;
        --model)
            [[ $# -ge 2 ]] || { echo "Missing --model argument" >&2; exit 2; }
            MODEL_KEY="$2"; shift 2 ;;
        --server-url)
            [[ $# -ge 2 ]] || { echo "Missing --server-url argument" >&2; exit 2; }
            SERVER_BASE_URL="$2"; shift 2 ;;
        --skip-generate) GENERATE_PROMPTS=0; shift ;;
        --skip-model-check) CHECK_SERVER_MODEL=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

# Select model-specific effective B200 compute throughput after parsing --model.
case "${MODEL_KEY,,}" in
    llama*) COMPUTE_EFFICIENCY="$LLAMA_COMPUTE_EFFICIENCY" ;;
    qwen*)  COMPUTE_EFFICIENCY="$QWEN_COMPUTE_EFFICIENCY" ;;
    *) echo "ERROR: No compute efficiency configured for model: $MODEL_KEY" >&2; exit 2 ;;
esac

COMPUTE_TFLOPS="$(python - "$PEAK_COMPUTE_TFLOPS" "$COMPUTE_EFFICIENCY" <<'PY'
import sys

peak, efficiency = map(float, sys.argv[1:])
if not (0 < efficiency <= 1 and 0 < peak < float("inf")):
    sys.exit("ERROR: Peak throughput must be positive and efficiency must be in (0, 1].")
print(f"{peak * efficiency:.12g}")
PY
)"

case "$GPU_TIER" in
    H200) SPLIT="memory" ;;
    B200) SPLIT="compute" ;;
    *) echo "ERROR: Specify --gpu H200 or --gpu B200" >&2; exit 2 ;;
esac

[[ -f "$PROMPT_GENERATOR" ]] || { echo "Missing generator: $PROMPT_GENERATOR" >&2; exit 1; }
(( ${#BETAS[@]} > 0 )) || { echo "BETAS cannot be empty" >&2; exit 1; }

# Derive the vLLM model ID directly from the generator's model-specific mapping.
# This ensures that prompt routing and the benchmark use the same model.
MODEL_HF="$(python - "$PROMPT_GENERATOR" "$MODEL_KEY" <<'PY'
import importlib.util
import sys
from pathlib import Path

path, key = Path(sys.argv[1]), sys.argv[2]
spec = importlib.util.spec_from_file_location('kcrit_prompt_generator', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
if key not in module.MODELS:
    raise SystemExit(f"Unknown model key {key!r}. Choices: {', '.join(module.MODELS)}")
print(module.MODELS[key]['hf_id'])
PY
)"

SERVER_BASE_URL="${SERVER_BASE_URL%/}"

if (( CHECK_SERVER_MODEL )); then
    command -v curl >/dev/null || { echo "ERROR: curl required to check server model" >&2; exit 1; }
    echo "Verifying the running vLLM server at ${SERVER_BASE_URL} ..."
    served_json="$(curl -fsS --max-time 10 "${SERVER_BASE_URL}/v1/models")" || {
        echo "ERROR: Cannot query ${SERVER_BASE_URL}/v1/models" >&2
        echo "Start the vLLM server first, or use --skip-model-check if it uses authentication." >&2
        exit 1
    }
    printf '%s' "$served_json" | python -c '
import json,sys
expected=sys.argv[1]
try:
    data=json.load(sys.stdin)
    ids=[x.get("id", "") for x in data.get("data", [])]
except (ValueError,AttributeError) as exc:
    sys.exit(f"ERROR: Malformed /v1/models response: {exc}")
if expected not in ids:
    sys.exit(f"ERROR: Server advertises {ids}, but benchmark model is {expected!r}. "
             "Use the matching running model, or --skip-model-check for a known alias.")
print("Confirmed running model:", expected)
' "$MODEL_HF"
fi

# Match Python's f'{beta:g}'.replace('.', 'p') filename convention.
beta_id() {
    local normalized
    printf -v normalized '%g' "$1"
    printf '%s' "${normalized//./p}"
}

prompt_prefix() {
    local dataset="$1" beta="$2"
    printf '%s/synthetic_prompts_%s_%s_beta_%s' \
        "$PROMPT_DIR" "$dataset" "$MODEL_KEY" "$(beta_id "$beta")"
}

for dataset in "${DATASETS[@]}"; do
    for beta in "${BETAS[@]}"; do
        base="$(prompt_prefix "$dataset" "$beta")"
        if (( GENERATE_PROMPTS )); then
            echo "Generating dataset=$dataset model=$MODEL_KEY beta=$beta compute_tflops=$COMPUTE_TFLOPS"
            python "$PROMPT_GENERATOR" \
                --dataset "$dataset" \
                --model "$MODEL_KEY" \
                --beta "$beta" \
                --N "$NUM_PROMPTS" \
                --seed "$SEED" \
                --compute-tflops "$COMPUTE_TFLOPS" \
                --bandwidth-gbps "$BANDWIDTH_GBPS" \
                --output-dir "$PROMPT_DIR"
        fi
        for suffix in "" "_compute" "_memory"; do
            [[ -f "${base}${suffix}.jsonl" ]] || {
                echo "Missing prompt file: ${base}${suffix}.jsonl" >&2; exit 1;
            }
        done
    done
done

LOG_DIR="${LOG_ROOT}/${GPU_TIER}/${MODEL_KEY}"
mkdir -p "$LOG_DIR"

# Avoid stale monitor processes if benchmark fails or script receives SIGINT.
NSMI_PID1=""; NSMI_PID2=""
cleanup_monitors() {
    if [[ -n "$NSMI_PID1" ]]; then
        kill "$NSMI_PID1" 2>/dev/null || true
        wait "$NSMI_PID1" 2>/dev/null || true
        NSMI_PID1=""
    fi
    if [[ -n "$NSMI_PID2" ]]; then
        kill "$NSMI_PID2" 2>/dev/null || true
        wait "$NSMI_PID2" 2>/dev/null || true
        NSMI_PID2=""
    fi
}
trap cleanup_monitors EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

benchmark_one() {
    local run="$1" dataset="$2" rate="$3" beta="$4" kind="$5" dataset_path="$6"
    local num_actual case_name power_log pcie_log scheduler_log result_filename

    [[ -f "$dataset_path" ]] || { echo "ERROR: Missing $dataset_path" >&2; return 1; }
    num_actual="$(wc -l < "$dataset_path")"
    num_actual="${num_actual//[[:space:]]/}"

    if (( num_actual == 0 )); then
        echo "SKIP: empty ${kind} split: ${dataset_path}"
        return 0
    fi

    # Include model, GPU, run, rate, beta and split in ALL filenames.
    case_name="${GPU_TIER}_${MODEL_KEY}_run_${run}_rate_${rate}_${dataset}_${kind}"
    if [[ "$kind" != "all" ]]; then
        case_name+="_beta_$(beta_id "$beta")"
    fi
    power_log="${LOG_DIR}/power_util_${case_name}.csv"
    pcie_log="${LOG_DIR}/pcie_util_${case_name}.csv"
    scheduler_log="${LOG_DIR}/scheduler_trace_${case_name}.log"
    result_filename="benchmark_results_${case_name}.log"

    printf '\n=== GPU=%s MODEL=%s RUN=%s DATASET=%s RATE=%s BETA=%s SPLIT=%s N=%s ===\n' \
        "$GPU_TIER" "$MODEL_HF" "$run" "$dataset" "$rate" "$beta" "$kind" "$num_actual"

    # Preserve any existing scheduler trace before running, so a stale file
    # cannot accidentally be reported as the output of the current benchmark.
    if [[ -f "$SCHEDULER_LOG_SRC" ]]; then
        mv "$SCHEDULER_LOG_SRC" "${LOG_DIR}/scheduler_preexisting_$(date +%s%N).log"
    fi

    nvidia-smi --query-gpu=utilization.gpu,utilization.memory,power.draw \
        --format=csv --loop-ms=200 > "$power_log" &
    NSMI_PID1=$!
    nvidia-smi dmon -s t -d 1 --format=csv > "$pcie_log" &
    NSMI_PID2=$!

    local extra_flags=()
    if (( SAVE_DETAILED )); then
        extra_flags+=(--save-detailed)
    fi

    # Benchmark EXACTLY the number of prompts in the selected split. This
    # prevents oversampling when the compute/memory partitions are < N.
    if vllm bench serve \
        --base-url "$SERVER_BASE_URL" \
        --model "$MODEL_HF" \
        --dataset-name custom \
        --dataset-path "$dataset_path" \
        --num-prompts "$num_actual" \
        --no-oversample \
        --request-rate "$rate" \
        --custom-output-len "$OUTPUT_LEN" \
        --percentile-metrics ttft \
        --metric-percentiles "50,90,95,99" \
        --result-dir "$LOG_DIR" \
        --result-filename "$result_filename" \
        --save-result \
        "${extra_flags[@]}"; then
        echo "Benchmark completed: ${LOG_DIR}/${result_filename}"
    else
        local status=$?
        cleanup_monitors
        echo "ERROR: vllm bench serve failed with exit code ${status}" >&2
        return "$status"
    fi

    cleanup_monitors
    if [[ -f "$SCHEDULER_LOG_SRC" ]]; then
        mv "$SCHEDULER_LOG_SRC" "$scheduler_log"
        echo "Saved scheduler trace: $scheduler_log"
    else
        echo "NOTE: No scheduler trace found at $SCHEDULER_LOG_SRC"
    fi
    echo "Saved power/PCIe logs: $power_log | $pcie_log"
}

printf '\nModel: %s (%s)\nGPU: %s -> %s split\n' "$MODEL_KEY" "$MODEL_HF" "$GPU_TIER" "$SPLIT"
echo "B200 routing model: ${COMPUTE_TFLOPS} effective TFLOP/s (peak=${PEAK_COMPUTE_TFLOPS}, efficiency=${COMPUTE_EFFICIENCY}), ${BANDWIDTH_GBPS} GB/s"
echo "Baselines run once per (run, dataset, rate), not once per beta."

for run in "${RUNS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for rate in "${REQUEST_RATES[@]}"; do
            # Homogeneous baseline: all sampled requests for this same model,
            # on the current GPU. Since seed and N are identical across betas,
            # the unsplit file is identical across beta configurations.
            base="$(prompt_prefix "$dataset" "${BETAS[0]}")"
            benchmark_one "$run" "$dataset" "$rate" "${BETAS[0]}" "all" "${base}.jsonl"

            # H200 only benchmarks memory split; B200 only benchmarks compute.
            for beta in "${BETAS[@]}"; do
                base="$(prompt_prefix "$dataset" "$beta")"
                benchmark_one "$run" "$dataset" "$rate" "$beta" "$SPLIT" "${base}_${SPLIT}.jsonl"
            done
        done
    done
done

echo "All ${GPU_TIER}/${MODEL_KEY} benchmarks complete."
