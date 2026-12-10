#!/usr/bin/env bash

set -Eeuo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# =================== CONFIGURATION ====================

# Model currently served by vLLM (one server/model per invocation).
MODEL="meta-llama/Llama-3.1-70B-Instruct"
MODEL_KEY="llama70b"  # Must match the model above in dump_kcrit.py.
# MODEL="Qwen/Qwen3-235B-A22B-Instruct-2507"
# MODEL_KEY="qwen235b"

# Same analytical defaults as dump_kcrit.py; change for the measured platform.
COMPUTE_TFLOPS=600
BANDWIDTH_GBPS=15
TP=8
STORE_OVERLAP=1

SWEEP_STEPS=8        # Target points, excluding K=0 baseline
MIN_FACTOR=0.1
MAX_FACTOR=10
CENTER_POWER=1       # 1=log spaced; 2=denser around kcrit
INTEGER_RATIO=1      # 1: K/T integer; 0: allow fractional ratios (K still integer)
INCLUDE_ZERO=1
CHUNK_SIZE=64       # MUST match LMCache server; set 64 for finer alignment
BLOCK_SIZE=16        # MUST match vLLM server
MAX_MODEL_LEN=131072 # MUST match the running vLLM server
ADD_SPECIAL_TOKENS=1 # Include tokenizer BOS, if any, in the intended token count
SEED=42
PRIME_PREFIX=1      # Preload shared prefix before each measured benchmark
PRIME_WAIT=1        # Seconds to allow asynchronous store to finish
SERVER_BASE_URL="http://127.0.0.1:8000"
prefill_tokens=("64" "128" "256" "512" "1024" "2048")

DATASET="custom"
NUM_PROMPTS=250
OUTPUT_LEN=1
MAX_CONCURRENCY=50

POWER_INTERVAL_MS=200

LOG_ROOT="kv_offload_serve_H200_kcrit"
DATASET_ROOT="offload_datasets_kcrit"

PCIE_MONITOR="./monitor_pcie.py"

# Idle measurement before and after benchmark
MONITOR_WARMUP=1
MONITOR_COOLDOWN=1

# ======================================================

NSMI_PID1=""
NSMI_PID2=""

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

# Ensure monitors are stopped if the script is interrupted
trap cleanup_monitors EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Generate the plan and datasets using the exact analytical function.
# --plan-only previews the sweep without requiring GPU monitoring or a tokenizer.
PLAN_ONLY=0
if [[ "${1:-}" == "--plan-only" ]]; then PLAN_ONLY=1; shift; fi
if (( $# )); then echo "Usage: $0 [--plan-only]" >&2; exit 2; fi

# Catch accidental served-model/model-key mismatches for the supplied models.
case "$MODEL_KEY:$MODEL" in
    llama70b:meta-llama/Llama-3.1-70B*|llama405b:meta-llama/Llama-3.1-405B*|qwen235b:Qwen/Qwen3-235B-A22B*|qwen30b:Qwen/Qwen3-30B-A3B*|deepseekv3:deepseek-ai/DeepSeek-V3*) ;;
    *) echo "ERROR: Verify MODEL and MODEL_KEY match (edit model check for custom paths)." >&2; exit 1 ;;
esac

DATASET_DIR="${DATASET_ROOT}/${MODEL}"
LOG_DIR="${LOG_ROOT}/${MODEL}"
mkdir -p "$DATASET_DIR" "$LOG_DIR"
extra=()
if (( PLAN_ONLY )); then extra+=(--plan-only); fi
if (( ! PLAN_ONLY )); then
    [[ -f "$PCIE_MONITOR" ]] || { echo "ERROR: Cannot find $PCIE_MONITOR" >&2; exit 1; }
    python -c 'import pynvml; import transformers' || { echo "Install nvidia-ml-py and transformers" >&2; exit 1; }
    command -v nvidia-smi >/dev/null
    command -v vllm >/dev/null
fi
python create_offload_datasets.py \
    --model "$MODEL" --model-key "$MODEL_KEY" \
    --compute-tflops "$COMPUTE_TFLOPS" --bandwidth-gbps "$BANDWIDTH_GBPS" \
    --tp "$TP" --store-overlap "$STORE_OVERLAP" \
    --prefill-tokens "${prefill_tokens[@]}" \
    --steps "$SWEEP_STEPS" --min-factor "$MIN_FACTOR" --max-factor "$MAX_FACTOR" \
    --center-power "$CENTER_POWER" --integer-ratio "$INTEGER_RATIO" \
    --include-zero "$INCLUDE_ZERO" --chunk-size "$CHUNK_SIZE" --block-size "$BLOCK_SIZE" \
    --max-model-len "$MAX_MODEL_LEN" --output-len "$OUTPUT_LEN" \
    --num-prompts "$NUM_PROMPTS" --seed "$SEED" --add-special-tokens "$ADD_SPECIAL_TOKENS" \
    --output-dir "$DATASET_DIR" "${extra[@]}"
PLAN="$DATASET_DIR/sweep_plan.csv"
# Python CSV output uses CRLF by default; normalize for bash read.
tr -d '\r' < "$PLAN" > "$LOG_DIR/sweep_plan.csv"
printf 'Model=%s\nModel key=%s\nCompute TFLOPS=%s\nBandwidth GB/s=%s\nTP=%s\nStore overlap=%s\nChunk=%s\nBlock=%s\nConcurrency=%s\n' \
    "$MODEL" "$MODEL_KEY" "$COMPUTE_TFLOPS" "$BANDWIDTH_GBPS" "$TP" "$STORE_OVERLAP" "$CHUNK_SIZE" "$BLOCK_SIZE" "$MAX_CONCURRENCY" > "$LOG_DIR/sweep_config.txt"
if (( PLAN_ONLY )); then cat "$LOG_DIR/sweep_plan.csv"; exit 0; fi

# Read generated plan without changing the existing K_T log naming convention.
{
    read -r header <&3
    while IFS=, read -r context prefill kcrit k_ratio actual_factor target_factors alignment status dataset_file prefix_file <&3; do
            CASE_NAME="${context}_${prefill}"

            DATASET_PATH="${DATASET_DIR}/${dataset_file}"

            POWER_LOG="${LOG_DIR}/power_util_${CASE_NAME}.csv"
            PCIE_LOG="${LOG_DIR}/pcie_util_${CASE_NAME}.csv"
            BENCHMARK_LOG="benchmark_results_rate_${CASE_NAME}.log"

            echo ""
            echo "========================================"
            echo "Model: $MODEL"
            echo "Cached tokens (K): $context"
            echo "New tokens (T): $prefill"
            echo "Predicted kcrit: $kcrit | actual K/T: $k_ratio | actual multiple: $actual_factor"
            echo "Requested multiples: $target_factors | status: $status"
            echo "Max concurrency: $MAX_CONCURRENCY"
            echo "========================================"

            if [[ ! -f "$DATASET_PATH" ]]; then
                echo "ERROR: Missing dataset: $DATASET_PATH" >&2
                exit 1
            fi

            # Prime the common prefix outside the measured window.
            if (( PRIME_PREFIX && context > 0 )); then
                python prime_prefix.py --base-url "$SERVER_BASE_URL" --model "$MODEL" \
                    --prefix "$DATASET_DIR/$prefix_file" --expected-tokens "$context" \
                    --add-special-tokens "$ADD_SPECIAL_TOKENS"
                sleep "$PRIME_WAIT"
            fi

            # ------------------------------------------
            # Start GPU power and utilization monitoring
            # ------------------------------------------

            nvidia-smi \
                --query-gpu=timestamp,index,utilization.gpu,utilization.memory,power.draw \
                --format=csv,nounits \
                --loop-ms="$POWER_INTERVAL_MS" \
                > "$POWER_LOG" &

            NSMI_PID1=$!

            # ------------------------------------------
            # Start high-frequency PCIe monitoring
            # ------------------------------------------

            python -u "$PCIE_MONITOR" > "$PCIE_LOG" &

            NSMI_PID2=$!

            # Collect idle measurements
            sleep "$MONITOR_WARMUP"

            # Verify both monitors are running
            if ! kill -0 "$NSMI_PID1" 2>/dev/null; then
                echo "ERROR: GPU power monitor failed."
                exit 1
            fi

            if ! kill -0 "$NSMI_PID2" 2>/dev/null; then
                echo "ERROR: PCIe monitor failed."
                exit 1
            fi

            # ------------------------------------------
            # Run benchmark
            # ------------------------------------------

            echo "Benchmark start: $(date +%s.%N)"

            BENCH_STATUS=0
            if (( ADD_SPECIAL_TOKENS )); then SPECIAL_JSON=true; else SPECIAL_JSON=false; fi
            vllm bench serve \
                --base-url "$SERVER_BASE_URL" \
                --backend vllm \
                --endpoint /v1/completions \
                --extra-body "{\"add_special_tokens\":$SPECIAL_JSON}" \
                --model "$MODEL" \
                --dataset-name "$DATASET" \
                --dataset-path "$DATASET_PATH" \
                --num-prompts "$NUM_PROMPTS" \
                --result-dir "$LOG_DIR" \
                --result-filename "$BENCHMARK_LOG" \
                --custom-output-len "$OUTPUT_LEN" \
                --percentile-metrics "ttft" \
				--request-rate "inf" \
                --max-concurrency "$MAX_CONCURRENCY" \
                --metric-percentiles "0.1,1,2.3,15.9,50,84.1,97.7,99,99.9" \
                --save-result \
                --save-detailed || BENCH_STATUS=$?

            echo "Benchmark end: $(date +%s.%N)"

            # Collect final measurements
            sleep "$MONITOR_COOLDOWN"

            # Stop monitoring processes
            cleanup_monitors

            if [[ "$BENCH_STATUS" -ne 0 ]]; then
                echo "ERROR: Benchmark failed for K=$context, T=$prefill"
                exit "$BENCH_STATUS"
            fi

            echo "Benchmark complete."
            echo "Saved logs:"
            echo "  ${LOG_DIR}/${BENCHMARK_LOG}"
            echo "  ${POWER_LOG}"
            echo "  ${PCIE_LOG}"

    done
} 3< "$LOG_DIR/sweep_plan.csv"

echo "All benchmarks complete."
