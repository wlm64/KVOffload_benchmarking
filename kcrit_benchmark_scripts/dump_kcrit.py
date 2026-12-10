# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 18:08:57 2026

@author: Willie
"""

#!/usr/bin/env python3

# ============================================================
# Configuration
# ============================================================

MODEL = "qwen235b"
COMPUTE_TFLOPS = 600
BANDWIDTH_GBPS = 15
PREFILL_TOKENS = [32, 64, 128, 256, 512, 700, 1024, 2048]
TP = 8
STORE_OVERLAP = 0.0  # 0 = no overlap, 1 = perfect overlap

# ============================================================
# Model Parameters
# ============================================================

MODELS = {
    "llama70b": {
        "active_params": 70e9,
        "attention_A": 2_621_440,
        "kv_bytes_per_token": 327_680,
        "kv_heads": 8,
    },
    "llama405b": {
        "active_params": 405e9,
        "attention_A": 8_257_536,
        "kv_bytes_per_token": 516_096,
        "kv_heads": 8,
    },
    "qwen235b": {
        "active_params": 22e9,
        "attention_A": 3_080_192,
        "kv_bytes_per_token": 192_512,
        "kv_heads": 4,
    },
    "qwen30b": {
        "active_params": 3.3e9,
        "attention_A": 786_432,
        "kv_bytes_per_token": 98_304,
        "kv_heads": 4,
    },
    "deepseekv3": {
        "active_params": 37e9,
        "attention_A": 5_000_000,
        "kv_bytes_per_token": 70_272,
        "kv_heads": None,  # MLA; no GQA replication adjustment
    },
}


def kappa_crit(T, model, compute_tflops, bandwidth_gbps,
               tp=1, store_overlap=0.0):

    N = model["active_params"]
    A = model["attention_A"]
    B_kv = model["kv_bytes_per_token"]

    C_eff = compute_tflops * 1e12
    BW = bandwidth_gbps * 1e9

    # Account for KV replication under tensor parallelism.
    H_kv = model["kv_heads"]
    replication = max(1, tp / H_kv) if H_kv else 1

    B_kv *= replication

    # Fraction of KV store latency that is exposed.
    alpha = 1.0 - store_overlap

    numerator = (
        BW * (2 * N + A * T / 2)
        - alpha * B_kv * C_eff
    )

    denominator = (
        B_kv * C_eff - A * T * BW
    )

    if denominator <= 0:
        if numerator < 0:
            raise ValueError("No conventional compute-to-memory crossover.")
        return float("inf")

    # Transfer-bound even without loading cached KV.
    if numerator <= 0:
        return 0.0

    return numerator / denominator


def main():
    model = MODELS[MODEL]

    print(f"Model:       {MODEL}")
    print(f"Compute:     {COMPUTE_TFLOPS} TFLOP/s")
    print(f"Bandwidth:   {BANDWIDTH_GBPS} GB/s")
    print(f"TP:          {TP}")

    H_kv = model["kv_heads"]
    replication = max(1, TP / H_kv) if H_kv else 1

    print(f"Replication: {replication:.1f}x")
    print(f"Effective KV: "
          f"{model['kv_bytes_per_token'] * replication / 1000:.3f} KB/token")

    print("\n Prefill (T) | Kappa Crit")
    print("-" * 28)

    for T in PREFILL_TOKENS:
        kcrit = kappa_crit(
            T, model, COMPUTE_TFLOPS, BANDWIDTH_GBPS,
            TP, STORE_OVERLAP
        )

        value = "NF" if kcrit == float("inf") else f"{kcrit:.3f}"
        print(f"{T:12d} | {value:>10}")


if __name__ == "__main__":
    main()