#!/usr/bin/env python3
"""Plan a kappa_crit sweep and create tokenizer-verified custom JSONL datasets."""
import argparse
import csv
import json
import math
import random
import re
from pathlib import Path

from dump_kcrit import MODELS, kappa_crit


def plan_cases(args):
    model = MODELS[args.model_key]
    rows = []
    for T in args.prefill_tokens:
        crit = kappa_crit(T, model, args.compute_tflops, args.bandwidth_gbps,
                          args.tp, args.store_overlap)
        # Integer K/T AND complete LMCache chunks (and vLLM blocks).
        step = math.lcm(args.chunk_size, args.block_size)
        if args.integer_ratio:
            step = math.lcm(step, T)
        cap = (args.max_model_len - args.output_len - T) // step
        if args.include_zero:
            if T + args.output_len > args.max_model_len:
                raise ValueError(f'T={T} exceeds maximum sequence length')
            rows.append(make_row(T, 0, crit, [], step, 'baseline'))
        if not math.isfinite(crit) or crit <= 0:
            print(f'WARNING: T={T}: kcrit={crit}; no positive finite crossover; skipping sweep.', flush=True)
            continue
        if cap < 1:
            print(f'WARNING: T={T}: no feasible positive aligned K', flush=True)
            continue
        targets = {}
        for i in range(args.steps):
            # Symmetric in log space, denser near 1 with center_power > 1.
            left = (args.steps - 1) // 2
            right = args.steps - 1 - left
            x = (i - left) / (left if i <= left else right)
            p = math.copysign(abs(x) ** args.center_power, x)
            factor = (args.min_factor ** (-p) if p < 0 else args.max_factor ** p)
            raw = T * crit * factor
            n = min(cap, max(1, math.floor(raw / step + 0.5)))
            K = n * step
            targets.setdefault(K, []).append((factor, raw))
        for K, vals in sorted(targets.items()):
            flags = []
            if len(vals) > 1:
                flags.append('merged')
            if any(raw > cap * step for _, raw in vals):
                flags.append('length_limited')
            if any(raw < step for _, raw in vals):
                flags.append('minimum_alignment')
            rows.append(make_row(T, K, crit, [v[0] for v in vals], step, ';'.join(flags) or 'rounded'))
        if len(targets) != args.steps:
            print(f'WARNING: T={T}: {args.steps} targets -> {len(targets)} unique positive points after alignment/cap', flush=True)
    return rows


def make_row(T, K, crit, factors, step, status):
    return dict(K=K, T=T, kcrit=crit, k_ratio=K/T,
                actual_factor=(K/T/crit if math.isfinite(crit) and crit > 0 else ''),
                target_factors=';'.join(f'{x:.8g}' for x in factors),
                alignment=step, status=status,
                dataset=f'synthetic_prompts_{K}_{T}.jsonl',
                prefix=f'synthetic_prompts_{K}_{T}.prefix.txt' if K else '')


def encode(tok, text, special):
    return tok.encode(text, add_special_tokens=special)


def word_pool(tok, n):
    # Use printable alphabetic words with exactly one leading-space token.
    # Distinct first suffix IDs ensure no two prompts share more than K tokens.
    words = []
    seen = set()
    for token_id in sorted(set(tok.get_vocab().values())):
        s = tok.decode([token_id], clean_up_tokenization_spaces=False)
        if not re.fullmatch(r' [A-Za-z]{2,24}', s):
            continue
        ids = encode(tok, s, False)
        if ids == [token_id] and token_id not in seen:
            words.append(s)
            seen.add(token_id)
        if len(words) >= max(n * 2, 1024):
            break
    if len(words) < n:
        raise ValueError(f'Only {len(words)} single-token suffix words found; need {n}')
    return words


def generate_case(tok, words, row, args, outdir):
    K, T = row['K'], row['T']
    rng = random.Random(f'{args.seed}:{args.model}:{K}:{T}')
    special = bool(args.add_special_tokens)
    prefix = ''
    prefix_ids = []
    if K:
        # Include any automatically inserted BOS in K, rather than shifting the chunk boundary.
        overhead = len(encode(tok, '', special))
        if K <= overhead:
            raise ValueError('K must exceed the tokenizer special-token overhead')
        for _ in range(50):
            candidate = ''.join(rng.choices(words, k=K-overhead))
            ids = encode(tok, candidate, special)
            if len(ids) == K:
                prefix, prefix_ids = candidate, ids
                break
        else:
            raise ValueError(f'Could not construct exact {K}-token prefix')
        (outdir / row['prefix']).write_text(prefix, encoding='utf-8')
    # K=0 has no intentional reuse, even if the tokenizer inserts a common BOS.
    suffix_len = T if K else T - len(encode(tok, '', special))
    if suffix_len < 1:
        raise ValueError('T too small for a nonempty prompt')
    used = set()
    first_words = words[:]
    rng.shuffle(first_words)
    path = outdir / row['dataset']
    tmp = path.with_suffix('.tmp')
    count = 0
    try:
        with tmp.open('w', encoding='utf-8') as f:
            for first in first_words:
                for _ in range(10):
                    text = prefix + first + ''.join(rng.choices(words, k=suffix_len-1))
                    ids = encode(tok, text, special)
                    if len(ids) != K+T or (K and ids[:K] != prefix_ids):
                        continue
                    first_new = ids[K] if K else ids[len(encode(tok, '', special))]
                    if first_new in used:
                        continue
                    used.add(first_new)
                    f.write(json.dumps({'prompt': text}) + '\n')
                    count += 1
                    break
                if count == args.num_prompts:
                    break
            if count != args.num_prompts:
                raise ValueError(f'Only constructed {count}/{args.num_prompts} exact prompts for K={K}, T={T}')
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f'Generated {count} prompts: {path} (exact K={K}, T={T})', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--model-key', required=True, choices=MODELS)
    p.add_argument('--compute-tflops', type=float, required=True)
    p.add_argument('--bandwidth-gbps', type=float, required=True)
    p.add_argument('--tp', type=int, default=8)
    p.add_argument('--store-overlap', type=float, default=0)
    p.add_argument('--prefill-tokens', type=int, nargs='+', required=True)
    p.add_argument('--steps', type=int, default=5)
    p.add_argument('--min-factor', type=float, default=.1)
    p.add_argument('--max-factor', type=float, default=10)
    p.add_argument('--center-power', type=float, default=2)
    p.add_argument('--chunk-size', type=int, default=256)
    p.add_argument('--block-size', type=int, default=16)
    p.add_argument('--integer-ratio', type=int, choices=(0,1), default=1)
    p.add_argument('--include-zero', type=int, choices=(0,1), default=1)
    p.add_argument('--max-model-len', type=int, default=131072)
    p.add_argument('--output-len', type=int, default=1)
    p.add_argument('--num-prompts', type=int, default=250)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--add-special-tokens', type=int, choices=(0,1), default=1)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--plan-only', action='store_true')
    args = p.parse_args()
    if (args.steps < 3 or not 0 < args.min_factor < 1 < args.max_factor
        or args.center_power <= 0 or min(args.chunk_size,args.block_size,args.tp,args.num_prompts,args.output_len,*args.prefill_tokens) <= 0
        or min(args.compute_tflops,args.bandwidth_gbps) <= 0 or not 0 <= args.store_overlap <= 1):
        p.error('Use at least 3 steps, positive sizes/rates, factors straddling 1, and store-overlap in [0,1].')
    rows = plan_cases(args)
    if not rows:
        raise SystemExit('No feasible cases')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.plan_only:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        words = word_pool(tok, args.num_prompts)
        for row in rows:
            generate_case(tok, words, row, args, args.output_dir)
    with (args.output_dir / 'sweep_plan.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} cases to {args.output_dir / "sweep_plan.csv"}', flush=True)


if __name__ == '__main__':
    main()
