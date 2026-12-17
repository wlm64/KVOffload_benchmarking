#!/usr/bin/env python3
"""Split sampled synthetic prefill requests using request-specific B200 kappa_crit(T).

A request goes to the memory-oriented H200 tier when:
    kappa_ratio = K / T >= beta * kappa_crit_B200(T).
Otherwise it goes to the compute-oriented B200 tier.

The analytic model is
    F_pf(K, T) = 2 * N_active + A * (K + T / 2)
    kappa_crit(T) = BW * (2*N_active + A*T/2) / (R*B_kv*C_eff - A*T*BW)
A non-positive denominator means no finite transfer-dominated crossover:
    kappa_crit(T) = +inf.

R = max(1, TP / KV heads) for independently retrieved KV replicas.
Compute and bandwidth are per GPU; their ideal TP factors cancel.
B200 default platform numbers (4.5 PFLOP/s, 64 GB/s) follow the analytical
assumptions in the paper, NOT independently calibrated dense effective rates.
Override both on the command line for a measured B200 setup.

The sharemoon dataset samples equal numbers of eligible ShareGPT and Mooncake
rows without replacement and alternates them in the unsplit output.

Synthetic prompt construction is intentionally similar to the original script.
The CSV K/T values drive classification; they are NOT guaranteed to exactly
match text tokenization of the generated prompts. Validate server-side token
counts and prefix-cache hits if physical fidelity matters.
"""

import argparse
import json
import os
import shutil
import sys
import time
from contextlib import ExitStack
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
        "kv_bytes_per_token": 192_512,
        "kv_heads": 4,
    },
    "llama70b": {
        "hf_id": "meta-llama/Llama-3.1-70B-Instruct",
        "active_params": 70e9,
        "attention_A": 2_621_440,
        "kv_bytes_per_token": 327_680,
        "kv_heads": 8,
    },
    "llama405b": {
        "hf_id": "meta-llama/Llama-3.1-405B-Instruct",
        "active_params": 405e9,
        "attention_A": 8_257_536,
        "kv_bytes_per_token": 516_096,
        "kv_heads": 8,
    },
    "qwen30b": {
        "hf_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
        "active_params": 3.3e9,
        "attention_A": 786_432,
        "kv_bytes_per_token": 98_304,
        "kv_heads": 4,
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


def kv_replication(model, tp):
    """Uniform GQA head sharding with independent per-rank KV retrieval."""
    heads = model["kv_heads"]
    if not isinstance(tp, (int, np.integer)) or tp < 1 or max(heads, tp) % min(heads, tp):
        raise ValueError(f"--tp must be positive and divide or be a multiple of {heads} KV heads")
    return max(1, tp // heads)


def kappa_crit(prefill_tokens, model, compute_tflops, bandwidth_gbps, tp=8):
    """Compute request-specific crossover; return inf if no finite positive crossover."""
    T = np.asarray(prefill_tokens, dtype=float)
    N = model["active_params"]
    A = model["attention_A"]
    B_kv = model["kv_bytes_per_token"] * kv_replication(model, tp)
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


def make_context(K):
    return "Hi" * max(K - 1, 0)


def make_prompt(K, T, rng):
    """Preserve the original text-generation convention for comparability."""
    question_words = rng.choice(VOCAB_WORDS, size=max(T - 1, 0))
    question = " ".join(question_words)
    context = make_context(K)
    return f"{context} {question}".strip()


def write_jsonl(path, items):
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def beta_id(beta):
    return f"{beta:g}".replace(".", "p")


def get_betas(args):
    if args.betas is None:
        betas = [args.beta]
    else:
        betas = [float(x.strip()) for x in args.betas.split(",") if x.strip()]
    if not betas or any(not np.isfinite(b) or b < 0 for b in betas):
        raise ValueError("--beta / --betas must contain finite nonnegative numbers")
    if len({beta_id(b) for b in betas}) != len(betas):
        raise ValueError("Duplicate beta values after filename normalization")
    return betas


def load_dataset(input_path):
    """Load and clean a source CSV using the original validation rules."""
    df = pd.read_csv(input_path)
    required = {"context_tokens", "question_tokens"}
    if not required.issubset(df.columns):
        raise ValueError(f"{input_path}: missing columns {sorted(required - set(df.columns))}")
    df = df.copy()
    df["context_tokens"] = pd.to_numeric(df["context_tokens"], errors="coerce")
    df["question_tokens"] = pd.to_numeric(df["question_tokens"], errors="coerce")
    df = df.dropna(subset=["context_tokens", "question_tokens"])
    df = df[(df["context_tokens"] >= 0) & (df["question_tokens"] > 0)]
    return df


def sample_sharemoon(args):
    """Sample an exact 50/50 mix and interleave ShareGPT and Mooncake rows."""
    if args.N % 2:
        raise ValueError("--dataset sharemoon requires an even --N for an exact 50/50 split")
    if args.csv_path is not None:
        raise ValueError("For sharemoon, use --sharegpt-csv-path and --mooncake-csv-path instead of --csv-path")
    source_paths = {
        "sharegpt": Path(args.sharegpt_csv_path or DATASETS["sharegpt"]),
        "mooncake": Path(args.mooncake_csv_path or DATASETS["mooncake"]),
    }
    half = args.N // 2
    samples = []
    for i, (source, path) in enumerate(source_paths.items()):
        df = load_dataset(path)
        # Filter before sampling so rejected lengths cannot skew the mixture.
        df = df[np.isfinite(df["context_tokens"]) & np.isfinite(df["question_tokens"])].copy()
        df = df[(df["context_tokens"] + df["question_tokens"] < args.max_context_tokens)
                & (df["question_tokens"] >= 1)]
        if len(df) < half:
            raise ValueError(f"sharemoon requires {half} eligible {source} rows; {path} has only {len(df)}")
        part = df.sample(n=half, replace=False, random_state=(args.seed + i) % (2**32)).copy()
        part["source_dataset"] = source
        part["_sharemoon_order"] = np.arange(half) * 2 + i
        samples.append(part)
    sampled = (pd.concat(samples, ignore_index=True)
               .sort_values("_sharemoon_order")
               .drop(columns="_sharemoon_order")
               .reset_index(drop=True))
    return sampled, " + ".join(str(p) for p in source_paths.values())


def sample_dataset(args):
    if args.dataset == "sharemoon":
        return sample_sharemoon(args)
    input_path = Path(args.csv_path or DATASETS[args.dataset])
    df = load_dataset(input_path)
    if len(df) < args.N:
        raise ValueError(f"Requested {args.N} samples but {input_path} has only {len(df)} valid rows")

    sampled = df.sample(n=args.N, replace=False, random_state=args.seed)
    sampled = sampled[
        (sampled["context_tokens"] + sampled["question_tokens"]) < args.max_context_tokens
    ].copy()
    return sampled, input_path


def run(args):
    model = MODELS[args.model]
    replication = kv_replication(model, args.tp)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    betas = get_betas(args)
    sampled, input_path = sample_dataset(args)
    sampled["K"] = sampled["context_tokens"].astype(int)
    sampled["T"] = sampled["question_tokens"].astype(int)
    sampled = sampled[sampled["T"] > 0].copy()
    sampled["kappa_ratio"] = sampled["K"] / sampled["T"]
    sampled["kappa_crit"] = kappa_crit(
        sampled["T"].to_numpy(), model, args.compute_tflops, args.bandwidth_gbps, tp=args.tp
    )

    n = len(sampled)
    print(f"Input: {input_path} | model: {args.model} ({model['hf_id']})", flush=True)
    print(f"TP={args.tp}, KV heads={model['kv_heads']}, KV replication={replication}x", flush=True)
    print(f"B200 model per GPU: {args.compute_tflops:g} TFLOP/s; {args.bandwidth_gbps:g} GB/s", flush=True)
    print(f"Samples retained: {n}/{args.N}; betas={betas}", flush=True)
    if args.dataset == "sharemoon":
        print("Source mix: " + ", ".join(
            f"{source}={count:,}" for source, count in sampled["source_dataset"].value_counts().items()
        ), flush=True)
    if n:
        print(f"Max K={sampled['K'].max():,}; Max T={sampled['T'].max():,}; "
              f"Total K={sampled['K'].sum():,}; Total T={sampled['T'].sum():,}", flush=True)
    print("Generating text ONCE and streaming it to all beta splits...", flush=True)

    k_ratio = sampled["kappa_ratio"].to_numpy()
    kcrit = sampled["kappa_crit"].to_numpy()
    is_memory = {}
    counts = {}
    paths = {}
    for beta in betas:
        threshold = np.zeros(n) if beta == 0 else beta * kcrit
        mask = k_ratio >= threshold
        is_memory[beta] = mask
        counts[beta] = (int((~mask).sum()), int(mask.sum()))
        base = out_dir / f"synthetic_prompts_{args.dataset}_{args.model}_beta_{beta_id(beta)}"
        paths[beta] = {
            "all": Path(f"{base}.jsonl"),
            "compute": Path(f"{base}_compute.jsonl"),
            "memory": Path(f"{base}_memory.jsonl"),
            "classification": Path(f"{base}_classification.csv"),
            "all_warmup": Path(f"{base}_warmup.jsonl"),
            "compute_warmup": Path(f"{base}_compute_warmup.jsonl"),
            "memory_warmup": Path(f"{base}_memory_warmup.jsonl"),
        }

        # Write a classification CSV for each beta; this is inexpensive compared
        # with constructing long synthetic prompt text.
        report_columns = ["K", "T", "kappa_ratio", "kappa_crit"]
        if args.dataset == "sharemoon":
            report_columns.insert(0, "source_dataset")
        report = sampled[report_columns].copy()
        report["tp"] = args.tp
        report["kv_heads"] = model["kv_heads"]
        report["kv_replication"] = replication
        report["effective_kv_bytes_per_token"] = model["kv_bytes_per_token"] * replication
        report["compute_tflops_per_gpu"] = args.compute_tflops
        report["bandwidth_gbps_per_gpu"] = args.bandwidth_gbps
        report["beta"] = beta
        report["threshold"] = threshold
        report["tier"] = np.where(mask, "memory", "compute")
        path = paths[beta]["classification"]
        tmp = path.with_name(path.name + ".tmp")
        report.to_csv(tmp, index=False)
        os.replace(tmp, path)
        c, m = counts[beta]
        print(f"  beta={beta:g}: compute={c} ({c/max(n,1):.1%}), "
              f"memory={m} ({m/max(n,1):.1%})", flush=True)

    # All synthetic contexts are nested prefixes of "Hi" repeated K-1 times.
    # One longest context per split is sufficient; never include question text.
    # Empty splits and splits with no nonempty context get empty warmup files.
    for beta in betas:
        mask = is_memory[beta]
        for kind, rows in (("all", sampled), ("compute", sampled[~mask]),
                           ("memory", sampled[mask])):
            max_k = int(rows["K"].max()) if len(rows) else 0
            context = make_context(max_k)
            target = paths[beta][f"{kind}_warmup"]
            tmp = target.with_name(target.name + ".tmp")
            write_jsonl(tmp, [{"prompt": context}] if context else [])
            os.replace(tmp, target)
            print(f"  beta={beta:g} {kind}: warmup max K={max_k:,}", flush=True)

    rng = np.random.default_rng(args.seed)
    first_beta = betas[0]
    produced = []
    started = time.monotonic()
    try:
        with ExitStack() as stack:
            writers = {}
            for beta in betas:
                writers[beta] = {}
                for kind in ("compute", "memory"):
                    target = paths[beta][kind]
                    tmp = target.with_name(target.name + ".tmp")
                    writers[beta][kind] = stack.enter_context(tmp.open("w", encoding="utf-8"))
                    produced.append((tmp, target))
            target = paths[first_beta]["all"]
            tmp = target.with_name(target.name + ".tmp")
            full_writer = stack.enter_context(tmp.open("w", encoding="utf-8"))
            produced.append((tmp, target))

            for i, row in enumerate(sampled.itertuples(index=False)):
                # Don't retain every generated prompt in large Python lists.
                line = json.dumps({"prompt": make_prompt(int(row.K), int(row.T), rng)},
                                  ensure_ascii=False) + "\n"
                full_writer.write(line)
                for beta in betas:
                    kind = "memory" if is_memory[beta][i] else "compute"
                    writers[beta][kind].write(line)
                if args.progress_every and ((i + 1) % args.progress_every == 0 or i + 1 == n):
                    print(f"  generated {i+1:,}/{n:,} prompts "
                          f"({time.monotonic() - started:.1f}s elapsed)", flush=True)

        # A completed file appears only after its writer has closed successfully.
        for tmp, target in produced:
            os.replace(tmp, target)
        # The unsplit prompt list is identical for every beta: use hardlinks to
        # avoid writing N copies of a potentially huge file. Fall back to copy
        # if a filesystem does not allow hardlinks.
        all_source = paths[first_beta]["all"]
        for beta in betas[1:]:
            destination = paths[beta]["all"]
            destination.unlink(missing_ok=True)
            try:
                os.link(all_source, destination)
            except OSError:
                shutil.copyfile(all_source, destination)
    except BaseException:
        for tmp, _ in produced:
            tmp.unlink(missing_ok=True)
        raise

    print(f"Completed {n:,} prompts across {len(betas)} beta thresholds in "
          f"{time.monotonic() - started:.1f}s", flush=True)
    for beta in betas:
        print(f"  beta={beta:g}: " + ", ".join(str(p) for p in paths[beta].values()), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=[*DATASETS, "sharemoon"], default="sharegpt")
    parser.add_argument("--csv-path", default=None, help="Override the dataset CSV path")
    parser.add_argument("--sharegpt-csv-path", default=None, help="Override ShareGPT CSV for sharemoon")
    parser.add_argument("--mooncake-csv-path", default=None, help="Override Mooncake CSV for sharemoon")
    parser.add_argument("--model", choices=MODELS, default="qwen235b", help="Choose model-specific parameters")
    parser.add_argument("--beta", type=float, default=1.0, help="Single multiple of per-request B200 kappa_crit(T)")
    parser.add_argument("--betas", default=None, help="Comma-separated beta sweep, e.g. 0.5,1,2,5,10 (prompts generated only once)")
    parser.add_argument("--progress-every", type=int, default=100, help="Print progress every N generated prompts (0 disables)")
    parser.add_argument("--N", type=int, default=5000, help="Number of rows to sample (before filtering for single datasets; exact even total for sharemoon)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tp", type=int, default=8,
                        help="Tensor parallel degree used for KV replication (default 8)")
    parser.add_argument("--compute-tflops", type=float, default=4500.0,
                        help="B200 per-GPU modeled compute throughput in TFLOP/s (default 4500)")
    parser.add_argument("--bandwidth-gbps", type=float, default=64.0,
                        help="B200 per-GPU unidirectional KV-loading bandwidth in GB/s (default 64)")
    parser.add_argument("--max-context-tokens", type=int, default=129000)
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    if not np.isfinite(args.beta) or args.beta < 0:
        parser.error("--beta must be a nonnegative finite number")
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")
    if args.N <= 0 or args.compute_tflops <= 0 or args.bandwidth_gbps <= 0:
        parser.error("--N, --compute-tflops, and --bandwidth-gbps must be positive")
    try:
        run(args)
    except ValueError as e:
        parser.error(str(e))

if __name__ == "__main__":
    main()