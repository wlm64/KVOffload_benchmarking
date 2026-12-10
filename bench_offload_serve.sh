#!/bin/bash

# =================== CONFIGURATION ====================

models=("meta-llama/Llama-3.1-70B-Instruct")

context_tokens=("0" "128" "256" "1024" "4096" "16384" "32768")
prefill_tokens=("64" "128" "256" "512" "1024" "2048")

DATASET="custom"
NUM_PROMPTS=250
OUTPUT_LEN=1
MAX_CONCURRENCY=50

POWER_INTERVAL_MS=200

DATASET_MODEL="Qwen/Qwen3-235B-A22B-Instruct-2507"
LOG_ROOT="kv_offload_serve_H200"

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

# Check PCIe monitoring dependencies
if [[ ! -f "$PCIE_MONITOR" ]]; then
    echo "ERROR: Cannot find $PCIE_MONITOR"
    exit 1
fi

if ! python -c "import pynvml" 2>/dev/null; then
    echo "ERROR: NVML Python bindings are not installed."
    echo "Run: pip install nvidia-ml-py"
    exit 1
fi

for MODEL in "${models[@]}"; do

    LOG_DIR="${LOG_ROOT}/${MODEL}"
    mkdir -p "$LOG_DIR"

    for context in "${context_tokens[@]}"; do
        for prefill in "${prefill_tokens[@]}"; do

            CASE_NAME="${context}_${prefill}"

            DATASET_PATH="offload_datasets/${DATASET_MODEL}/synthetic_prompts_${CASE_NAME}.jsonl"

            POWER_LOG="${LOG_DIR}/power_util_${CASE_NAME}.csv"
            PCIE_LOG="${LOG_DIR}/pcie_util_${CASE_NAME}.csv"
            BENCHMARK_LOG="benchmark_results_rate_${CASE_NAME}.log"

            echo ""
            echo "========================================"
            echo "Model: $MODEL"
            echo "Cached tokens (K): $context"
            echo "New tokens (T): $prefill"
            echo "Max concurrency: $MAX_CONCURRENCY"
            echo "========================================"

            if [[ ! -f "$DATASET_PATH" ]]; then
                echo "WARNING: Missing dataset: $DATASET_PATH"
                echo "Skipping benchmark."
                continue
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

            vllm bench serve \
                --model "$MODEL" \
                --dataset-name "$DATASET" \
                --dataset-path "$DATASET_PATH" \
                --num-prompts "$NUM_PROMPTS" \
                --result-dir "$LOG_DIR" \
                --result-filename "$BENCHMARK_LOG" \
                --custom-output-len "$OUTPUT_LEN" \
                --percentile-metrics "ttft" \
                --max-concurrency "$MAX_CONCURRENCY" \
                --metric-percentiles "0.1,1,2.3,15.9,50,84.1,97.7,99,99.9" \
                --save-result \
                --save-detailed

            BENCH_STATUS=$?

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
    done
done

echo "All benchmarks complete."
