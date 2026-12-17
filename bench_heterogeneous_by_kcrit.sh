#!/usr/bin/env bash
# Run per-request kappa_crit(T) splits from split_prompts_by_kcrit_tp.py.
#
#  H200: benchmark the *_memory.jsonl split.
#  B200: benchmark the *_compute.jsonl split.
#  Both: benchmark the identical unsplit *_beta_<first beta>.jsonl dataset as
#        the homogeneous (all-requests-on-this-GPU) baseline, once/run/rate.
#
# Usage:
#   bash bench_heterogeneous_by_kcrit_tp.sh --gpu H200 --model qwen235b
#   bash bench_heterogeneous_by_kcrit_tp.sh --gpu H200 --model llama70b
#   bash bench_heterogeneous_by_kcrit_tp.sh --gpu B200 --model llama70b
#   bash bench_heterogeneous_by_kcrit_tp.sh --gpu H200 --skip-generate
#   bash bench_heterogeneous_by_kcrit_tp.sh --gpu B200 --skip-model-check
#
# Before launching, start vllm serve with the SAME canonical model ID obtained
# from the generator's MODELS dictionary, e.g.:
#   vllm serve Qwen/Qwen3-235B-A22B-Instruct-2507 ...
# If the server uses --served-model-name with a custom alias, set that alias to
# the canonical HF ID or use --skip-model-check after verifying it manually.

set -Eeuo pipefail

# =================== CONFIGURATION ====================
REQUEST_RATES=("inf")          # e.g. ("10" "25" "50")
DATASETS=("sharemoon" "mooncake" "sharegpt")          # sharegpt, mooncake, narrativeqa, docfinqa
BETAS=( ".1" "1" "10")
RUNS=(1 2 3)

MODEL_KEY="qwen235b"           # must exist in generator MODELS
GPU_TIER=""                    # REQUIRED: --gpu H200 or --gpu B200
NUM_PROMPTS=5000               # rows sampled by prompt generator; each split may be smaller
OUTPUT_LEN=1
SEED=1
TP=8  # routing only; match the running server
PEAK_COMPUTE_TFLOPS=2250     # B200 peak/reference rate used for routing
LLAMA_COMPUTE_EFFICIENCY=0.70 # Fraction of peak for LLaMA
QWEN_COMPUTE_EFFICIENCY=0.45  # Fraction of peak for Qwen
BANDWIDTH_GBPS=30            # B200 host->GPU bandwidth used for routing threshold
PROMPT_GENERATOR="./split_prompts_by_kcrit_tp.py"
PROMPT_DIR="./synthetic_prompts"
LOG_ROOT="./logs2"
SERVER_BASE_URL="http://127.0.0.1:8000"
SCHEDULER_LOG_SRC="/home/ec2-user/test_scheduler_trace.log"
GENERATE_PROMPTS=1
CHECK_SERVER_MODEL=1
SAVE_DETAILED=1
WARMUP_ENABLED=1               # Prime only the intended shared context before each case
WARMUP_SETTLE_SEC=5            # Allow asynchronous CPU stores to finish (not a guarantee)
WARMUP_TIMEOUT_SEC=1800        # Timeout for a long prefix prefill
RESET_CACHE_BEFORE_CASE=1      # Clear previous measured suffixes (dedicated servers only)
RESET_GPU_AFTER_WARMUP=0       # Set to 1 if GPU prefix caching is enabled; eager offload only
CACHE_RESET_RETRIES=15
CACHE_RESET_RETRY_SEC=2
# =====================================================

usage() {
    cat <<'EOF'
Usage: bash bench_heterogeneous_by_kcrit_tp.sh --gpu H200|B200 [options]

Options:
  --gpu H200|B200       H200 runs memory split; B200 runs compute split (required)
  --tp N                Routing tensor parallel degree (default 8)
  --model KEY           Generator model key, e.g. qwen235b, llama70b (default qwen235b)
  --server-url URL      vLLM API base URL (default http://127.0.0.1:8000)
  --skip-generate       Reuse existing JSONL splits (and warmup files)
  --skip-warmup         Disable prefix warmup
  --skip-cache-reset    Do not clear caches before each case (may contaminate results)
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
        --tp)
            [[ $# -ge 2 ]] || { echo "Missing --tp argument" >&2; exit 2; }
            TP="$2"; shift 2 ;;
        --model)
            [[ $# -ge 2 ]] || { echo "Missing --model argument" >&2; exit 2; }
            MODEL_KEY="$2"; shift 2 ;;
        --server-url)
            [[ $# -ge 2 ]] || { echo "Missing --server-url argument" >&2; exit 2; }
            SERVER_BASE_URL="$2"; shift 2 ;;
        --skip-generate) GENERATE_PROMPTS=0; shift ;;
        --skip-warmup) WARMUP_ENABLED=0; shift ;;
        --skip-cache-reset) RESET_CACHE_BEFORE_CASE=0; shift ;;
        --skip-model-check) CHECK_SERVER_MODEL=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

[[ "$TP" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid --tp" >&2; exit 2; }
# Keep new splits and results separate from pre-TP runs.
PROMPT_DIR="${PROMPT_DIR}/tp${TP}"
LOG_ROOT="${LOG_ROOT}/tp${TP}"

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
                --tp "$TP" \
                --compute-tflops "$COMPUTE_TFLOPS" \
                --bandwidth-gbps "$BANDWIDTH_GBPS" \
                --output-dir "$PROMPT_DIR"
        fi
        suffixes=("" "_compute" "_memory")
        if (( WARMUP_ENABLED )); then
            suffixes+=("_warmup" "_compute_warmup" "_memory_warmup")
        fi
        for suffix in "${suffixes[@]}"; do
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

# Use the development reset API on a dedicated benchmark server. Require an
# explicit success response for external resets rather than silently accepting
# a version that might ignore reset_external. A local-only legacy reset can
# return an empty body. No reset is performed while requests are running.
reset_case_cache() {
    local external="$1" response attempt
    for ((attempt=1; attempt<=CACHE_RESET_RETRIES; attempt++)); do
        if response="$(curl -fsS --max-time 60 -X POST \
            "${SERVER_BASE_URL}/reset_prefix_cache?reset_external=${external}")" &&
            python -c 'import json, sys
body, external = sys.argv[1:]
if not body.strip():
    sys.exit(0 if external == "false" else 1)
try:
    sys.exit(0 if json.loads(body).get("success") is True else 1)
except (ValueError, AttributeError):
    sys.exit(1)
' "$response" "$external"; then
            echo "Cache reset succeeded (reset_external=${external})"
            return 0
        fi
        echo "Cache reset not confirmed (attempt ${attempt}/${CACHE_RESET_RETRIES})" >&2
        if (( attempt < CACHE_RESET_RETRIES )); then sleep "$CACHE_RESET_RETRY_SEC"; fi
    done
    echo "ERROR: Cache reset failed. Enable VLLM_SERVER_DEV_MODE=1 on a dedicated server and check connector support." >&2
    echo "For older versions, clear both caches separately or use --skip-cache-reset only if intentional." >&2
    return 1
}

warmup_one() {
    local dataset_path="$1" case_name="$2"
    local warmup_path="${dataset_path%.jsonl}_warmup.jsonl"
    local warmup_log="${LOG_DIR}/warmup_${case_name}.log"

    [[ -f "$warmup_path" ]] || { echo "ERROR: Missing $warmup_path" >&2; return 1; }
    if [[ ! -s "$warmup_path" ]]; then
        echo "No nonempty shared context to warm: $warmup_path"
        return 0
    fi
    echo "Priming CPU KV cache from $warmup_path (prefix only)"
    # Direct raw completion request: no readiness probe, no cache salt, no
    # measured suffix. Wait for the entire response before proceeding.
    if ! python - "$SERVER_BASE_URL" "$MODEL_HF" "$warmup_path" "$WARMUP_TIMEOUT_SEC" <<'PYWARM' | tee "$warmup_log"
import json
import os
import sys
import urllib.request

base_url, model, path, timeout = sys.argv[1:]
with open(path, encoding="utf-8") as f:
    for line in f:
        prompt = json.loads(line)["prompt"]
        payload = {"model": model, "prompt": prompt, "max_tokens": 1,
                   "temperature": 0, "stream": False}
        headers = {"Content-Type": "application/json"}
        if os.environ.get("OPENAI_API_KEY"):
            headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
        req = urllib.request.Request(base_url + "/v1/completions",
                                     data=json.dumps(payload).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            result = json.load(resp)
        if not result.get("choices") or result.get("error"):
            raise RuntimeError(f"Warmup completion failed: {result}")
        print("Warmup completed:", json.dumps(result.get("usage", {})), flush=True)
PYWARM
    then
        echo "ERROR: Warmup request failed; see $warmup_log" >&2
        return 1
    fi
    sleep "$WARMUP_SETTLE_SEC"
    if (( RESET_GPU_AFTER_WARMUP )); then
        # Keep external/CPU cache intact. Only meaningful with eager offload.
        reset_case_cache false
    fi
    echo "Warmup finished: $warmup_log"
}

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

    if (( RESET_CACHE_BEFORE_CASE )); then
        reset_case_cache true
    fi
    if (( WARMUP_ENABLED )); then
        warmup_one "$dataset_path" "$case_name"
        # The measured scheduler trace must not contain warmup requests.
        if [[ -f "$SCHEDULER_LOG_SRC" ]]; then
            mv "$SCHEDULER_LOG_SRC" "${LOG_DIR}/scheduler_warmup_${case_name}.log"
        fi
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
        --backend openai \
        --endpoint /v1/completions \
        --skip-chat-template \
        --ready-check-timeout-sec 0 \
        --num-warmups 0 \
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
echo "B200 routing model (TP=$TP): ${COMPUTE_TFLOPS} effective TFLOP/s (peak=${PEAK_COMPUTE_TFLOPS}, efficiency=${COMPUTE_EFFICIENCY}), ${BANDWIDTH_GBPS} GB/s"
echo "Warmup=${WARMUP_ENABLED}; reset before case=${RESET_CACHE_BEFORE_CASE}; GPU reset after warmup=${RESET_GPU_AFTER_WARMUP}"
#echo "Baselines run once per (run, dataset, rate), not once per beta."

for run in "${RUNS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
        for rate in "${REQUEST_RATES[@]}"; do
            # Homogeneous baseline: all sampled requests for this same model,
            # on the current GPU. Since seed and N are identical across betas,
            # the unsplit file is identical across beta configurations.
            # base="$(prompt_prefix "$dataset" "${BETAS[0]}")"
            # benchmark_one "$run" "$dataset" "$rate" "${BETAS[0]}" "all" "${base}.jsonl"

            # H200 only benchmarks memory split; B200 only benchmarks compute.
            for beta in "${BETAS[@]}"; do
                base="$(prompt_prefix "$dataset" "$beta")"
                benchmark_one "$run" "$dataset" "$rate" "$beta" "$SPLIT" "${base}_${SPLIT}.jsonl"
            done
        done
    done
done

echo "All ${GPU_TIER}/${MODEL_KEY} benchmarks complete."
