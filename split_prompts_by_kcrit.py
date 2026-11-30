#!/usr/bin/env python3
"""Split sampled synthetic prefill requests using request-specific B200 kappa_crit(T).

A request goes to the memory-oriented H200 tier when:
    kappa_ratio = K / T >= beta * kappa_crit_B200(T).
Otherwise it goes to the compute-oriented B200 tier.

The analytic model is
    F_pf(K, T) = 2 * N_active + A * (K + T / 2)
    kappa_crit(T) = BW * (2*N_active + A*T/2) / (B_kv*C_eff - A*T*BW)
A non-positive denominator means no finite transfer-dominated crossover:
    kappa_crit(T) = +inf.

B200 default platform numbers (4.5 PFLOP/s, 64 GB/s) follow the analytical
assumptions in the paper, NOT independently calibrated dense effective rates.
Override both on the command line for a measured B200 setup.

Synthetic prompt construction is intentionally similar to the original script.
The CSV K/T values drive classification; they are NOT guaranteed to exactly
match text tokenization of the generated prompts. Validate server-side token
counts and prefix-cache hits if physical fidelity matters.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATASETS = {
    "sharegpt": "sharegpt_effective_prefill.csv",
    "narrativeqa": "narrativeqa_token_counts_all_splits.csv",
    "docfinqa": "docfinqa_token_counts_all_splits.csv",
    "mooncake": "mooncake_toolagent_effective_prefill.csv",
}

# Parameter counts: active parameters per token (NOT the total MoE parameter count).
# Attention coefficient A = 4 * n_layers * d_attention (FLOPs / token / context-token).
# B_kv is the per-token cached KV footprint in decimal bytes.
MODELS = {
    "qwen235b": {
        "hf_id": "Qwen/Qwen3-235B-A22B-Instruct-2507",
        "active_params": 22e9,
        "attention_A": 3_080_192,
        "kv_bytes_per_token": 192_000,
    },
    "llama70b": {
        "hf_id": "meta-llama/Llama-3.1-70B-Instruct",
        "active_params": 70e9,
        "attention_A": 2_621_440,
        "kv_bytes_per_token": 328_000,
    },
    "llama405b": {
        "hf_id": "meta-llama/Llama-3.1-405B-Instruct",
        "active_params": 405e9,
        "attention_A": 8_257_536,
        "kv_bytes_per_token": 516_000,
    },
    "qwen30b": {
        "hf_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "active_params": 3.3e9,
        "attention_A": 786_432,
        "kv_bytes_per_token": 98_000,
    },
}

VOCAB_WORDS = (
    "the be to of and a in that have I it for not on with he "
    "as you do at this but his by from they we say her she or "
    "an will my one all would there their what so up out if about "
    "who get which go me when make can like time no just him know "
    "take people into year your good some could them see other than "
    "then now look only come its over think also back after use two "
    "how our work first well way even new want because any these give "
    "day most us is am are was were been has had does did says said goes went "
    "makes made knows knew thinks thought sees saw comes came takes took wants wanted"
).split()


def kappa_crit(prefill_tokens, model, compute_tflops, bandwidth_gbps):
    """Compute request-specific crossover; return inf if no finite positive crossover."""
    T = np.asarray(prefill_tokens, dtype=float)
    N = model["active_params"]
    A = model["attention_A"]
    B_kv = model["kv_bytes_per_token"]
    C_eff = compute_tflops * 1e12
    BW = bandwidth_gbps * 1e9
    denominator = B_kv * C_eff - A * T * BW
    numerator = BW * (2 * N + A * T / 2)
    return np.divide(
        numerator,
        denominator,
        out=np.full(T.shape, np.inf, dtype=float),
        where=denominator > 0,
    )


def make_prompt(K, T, rng):
    """Preserve the original text-generation convention for comparability."""
    question_words = rng.choice(VOCAB_WORDS, size=max(T - 1, 0))
    question = " ".join(question_words)
    context = "Hi" * max(K - 1, 0)
    return f"{context} {question}".strip()


def write_jsonl(path, items):
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def run(args):
    input_path = Path(args.csv_path or DATASETS[args.dataset])
    model = MODELS[args.model]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    required = {"context_tokens", "question_tokens"}
    if not required.issubset(df.columns):
        raise ValueError(f"{input_path}: missing columns {sorted(required - set(df.columns))}")
    df = df.copy()
    df["context_tokens"] = pd.to_numeric(df["context_tokens"], errors="coerce")
    df["question_tokens"] = pd.to_numeric(df["question_tokens"], errors="coerce")
    df = df.dropna(subset=["context_tokens", "question_tokens"])
    df = df[(df["context_tokens"] >= 0) & (df["question_tokens"] > 0)]

    if len(df) < args.N:
        raise ValueError(f"Requested {args.N} samples but {input_path} has only {len(df)} valid rows")

    # Keep original order of operations: sample N first, then skip overlong samples.
    sampled = df.sample(n=args.N, replace=False, random_state=args.seed)
    sampled = sampled[
        (sampled["context_tokens"] + sampled["question_tokens"]) < args.max_context_tokens
    ].copy()
    sampled["K"] = sampled["context_tokens"].astype(int)
    sampled["T"] = sampled["question_tokens"].astype(int)
    sampled = sampled[sampled["T"] > 0].copy()

    sampled["kappa_ratio"] = sampled["K"] / sampled["T"]
    sampled["kappa_crit"] = kappa_crit(
        sampled["T"].to_numpy(), model, args.compute_tflops, args.bandwidth_gbps
    )
    sampled["threshold"] = args.beta * sampled["kappa_crit"]
    # For beta=0: explicitly route ALL requests to memory; avoid 0*inf => NaN.
    if args.beta == 0:
        sampled["threshold"] = 0.0
    sampled["tier"] = np.where(
        sampled["kappa_ratio"] >= sampled["threshold"], "memory", "compute"
    )

    rng = np.random.default_rng(args.seed)
    all_prompts, compute_prompts, memory_prompts = [], [], []
    for row in sampled.itertuples(index=False):
        item = {"prompt": make_prompt(int(row.K), int(row.T), rng)}
        all_prompts.append(item)
        if row.tier == "memory":
            memory_prompts.append(item)
        else:
            compute_prompts.append(item)

    beta_str = f"{args.beta:g}".replace(".", "p")
    base = f"synthetic_prompts_{args.dataset}_{args.model}_beta_{beta_str}"
    all_path = out_dir / f"{base}.jsonl"
    compute_path = out_dir / f"{base}_compute.jsonl"
    memory_path = out_dir / f"{base}_memory.jsonl"
    summary_path = out_dir / f"{base}_classification.csv"
    write_jsonl(all_path, all_prompts)
    write_jsonl(compute_path, compute_prompts)
    write_jsonl(memory_path, memory_prompts)
    sampled[["K", "T", "kappa_ratio", "kappa_crit", "threshold", "tier"]].to_csv(
        summary_path, index=False
    )

    n = len(all_prompts)
    print(f"Input: {input_path} | model: {args.model} ({model['hf_id']})")
    print(f"B200 model: {args.compute_tflops:g} TFLOP/s; {args.bandwidth_gbps:g} GB/s")
    print(f"Routing: K/T >= {args.beta:g} * kappa_crit(T) -> memory (H200)")
    print(f"Samples retained: {n}/{args.N}")
    print(f"Compute (B200): {len(compute_prompts)} ({len(compute_prompts)/n:.1%})" if n else "Compute: 0")
    print(f"Memory  (H200): {len(memory_prompts)} ({len(memory_prompts)/n:.1%})" if n else "Memory: 0")
    print(f"Wrote: {all_path}\n       {compute_path}\n       {memory_path}\n       {summary_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=DATASETS, default="sharegpt")
    parser.add_argument("--csv-path", default=None, help="Override the dataset CSV path")
    parser.add_argument("--model", choices=MODELS, default="qwen235b", help="Choose model-specific parameters")
    parser.add_argument("--beta", type=float, default=1.0, help="Multiple of per-request B200 kappa_crit(T)")
    parser.add_argument("--N", type=int, default=5000, help="Number of CSV rows to sample before length filtering")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--compute-tflops", type=float, default=4500.0,
                        help="B200 modeled compute throughput in TFLOP/s (default 4500)")
    parser.add_argument("--bandwidth-gbps", type=float, default=32,
                        help="B200 unidirectional KV-loading bandwidth in GB/s (default 64)")
    parser.add_argument("--max-context-tokens", type=int, default=262144)
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    if not np.isfinite(args.beta) or args.beta < 0:
        parser.error("--beta must be a nonnegative finite number")
    if args.N <= 0 or args.compute_tflops <= 0 or args.bandwidth_gbps <= 0:
        parser.error("--N, --compute-tflops, and --bandwidth-gbps must be positive")
    run(args)

if __name__ == "__main__":
    main()
