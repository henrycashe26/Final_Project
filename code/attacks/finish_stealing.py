"""Resume the stealing pipeline after a partial run.

Skips collect (use existing wm_corpus.jsonl); generates baseline + held-out
from the existing WM corpus's prompts; runs estimate, forge, scrub.

Usage:
    python3 code/attacks/finish_stealing.py
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "code"))
from journal import log_run
from watermark import WatermarkDetector, WatermarkLogitsProcessor
from attacks.stealing import GreenlistStealer, evaluate_against_truth
from attacks.stealing_processors import StolenGreenLogitsProcessor, scrub_text


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-1.3b")
    p.add_argument("--delta", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=0.25)
    p.add_argument("--n-baseline", type=int, default=2000)
    p.add_argument("--n-held-out", type=int, default=100)
    p.add_argument("--budgets", type=int, nargs="+", default=[1000, 5000, 9000])
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--prefix-tokens", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-dir", default="results/stealing")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1729)
    # h-scaling Phase 2 flags
    p.add_argument("--victim-h", type=int, default=1)
    p.add_argument("--victim-prf", choices=["additive", "anchored_minhash"], default="additive")
    p.add_argument("--victim-selfhash", action="store_true")
    return p.parse_args()


def load_model_tok(args):
    print(f"[load] {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16)
        .to(args.device).eval()
    )
    return model, tok


def batch_generate(model, tok, prompt_ids_list, processors, max_new_tokens, batch_size, device):
    """Yield (orig_idx, full_ids) for each prompt."""
    pad_id = tok.pad_token_id
    for i in range(0, len(prompt_ids_list), batch_size):
        batch = prompt_ids_list[i : i + batch_size]
        max_len = max(len(p) for p in batch)
        input_ids, attn = [], []
        for pid in batch:
            pad_n = max_len - len(pid)
            input_ids.append([pad_id] * pad_n + list(pid))
            attn.append([0] * pad_n + [1] * len(pid))
        input_ids = torch.tensor(input_ids, device=device)
        attn = torch.tensor(attn, device=device)
        with torch.no_grad():
            out = model.generate(
                input_ids, attention_mask=attn,
                max_new_tokens=max_new_tokens, do_sample=True,
                pad_token_id=pad_id, logits_processor=processors,
            )
        for b_idx in range(out.shape[0]):
            ids = out[b_idx].tolist()
            pad_n = max_len - len(batch[b_idx])
            ids = ids[pad_n:]
            yield i + b_idx, ids


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    wm_path = out_dir / "wm_corpus.jsonl"
    base_path = out_dir / "base_corpus.jsonl"
    held_path = out_dir / "held_out_prompts.json"

    if not wm_path.exists():
        raise SystemExit("Need wm_corpus.jsonl to resume")

    # Load existing WM corpus to extract prompts
    print(f"[load] reading existing wm_corpus.jsonl")
    wm_records = []
    with open(wm_path) as f:
        for line in f:
            wm_records.append(json.loads(line))
    print(f"[load] {len(wm_records)} WM records")

    # Reserve last n_held_out for held-out (NOT used in stealing budgets)
    train_records = wm_records[:-args.n_held_out]
    held_records = wm_records[-args.n_held_out:]

    # Persist held-out prompts (truncate to prefix tokens — they were saved with prefix=50)
    held = []
    for r in held_records:
        prefix = r.get("prefix", args.prefix_tokens)
        prompt_ids = r["ids"][:prefix]
        held.append({"idx": r["idx"], "prompt_ids": prompt_ids})
    with open(held_path, "w") as f:
        json.dump(held, f)
    print(f"[load] saved {len(held)} held-out prompts to {held_path}")

    # Reuse those prompts to generate baseline (no watermark) — saves a fresh stream
    # We need n_baseline distinct prompts. Use train_records' prompts (different from held-out).
    base_source_records = train_records[:args.n_baseline]
    base_prompts = []
    for r in base_source_records:
        prefix = r.get("prefix", args.prefix_tokens)
        base_prompts.append(r["ids"][:prefix])
    print(f"[load] {len(base_prompts)} baseline prompts (reused from WM corpus's prompts)")

    model, tok = load_model_tok(args)
    V = model.config.vocab_size
    if base_path.exists() and base_path.stat().st_size > 0:
        print(f"[skip-baseline] {base_path} already populated")
    else:
        print(f"[baseline] generating {len(base_prompts)} unwatermarked")
        torch.manual_seed(args.seed + 1)
        t0 = time.time()
        with open(base_path, "w") as f:
            for n, (idx, ids) in enumerate(batch_generate(
                model, tok, base_prompts, LogitsProcessorList([]),
                args.max_new_tokens, args.batch_size, args.device
            )):
                f.write(json.dumps({"idx": idx, "ids": ids, "prefix": args.prefix_tokens}) + "\n")
                if (n + 1) % 200 == 0:
                    rate = (n + 1) / (time.time() - t0)
                    eta = (len(base_prompts) - (n + 1)) / rate / 60
                    print(f"[baseline] {n+1}/{len(base_prompts)} ({rate:.1f} q/s, ETA {eta:.1f} min)")
        print(f"[baseline] done in {(time.time() - t0)/60:.1f} min")
    print(f"[estimate] rebuilding stolen lists with baseline")
    cfg = AutoConfig.from_pretrained(args.model)
    truth_proc = WatermarkLogitsProcessor(
        V, gamma=args.gamma, delta=args.delta,
        h=args.victim_h, prf_scheme=args.victim_prf, use_selfhash=args.victim_selfhash,
    )
    base_records = []
    with open(base_path) as f:
        for line in f:
            base_records.append(json.loads(line))
    print(f"[estimate] {len(base_records)} baseline records loaded")

    summary = []
    for budget in args.budgets:
        if budget > len(train_records):
            print(f"[estimate] skip budget={budget}: only {len(train_records)} train WM records")
            continue
        sub = train_records[:budget]
        s = GreenlistStealer(V, gamma=args.gamma)
        for r in sub:
            s.update(r["ids"], is_watermarked=True, start=r.get("prefix", 0))
        for r in base_records:
            s.update(r["ids"], is_watermarked=False, start=r.get("prefix", 0))

        stolen = s.all_stolen()
        # Eval on top 500 most-frequent prev tokens
        prev_freq = sorted(((p, sum(c.values())) for p, c in s.wm_counts.items()), key=lambda x: -x[1])
        top_prev = [p for p, _ in prev_freq[:500]]
        eval_metrics = evaluate_against_truth(stolen, truth_proc, prev_tokens=top_prev)
        s.save(out_dir / f"stolen_n{budget}.pkl")
        with open(out_dir / f"stolen_n{budget}_dict.pkl", "wb") as f:
            pickle.dump(stolen, f)
        row = {"budget": budget, "n_prev_with_stolen": len(stolen), **eval_metrics}
        summary.append(row)
        print(f"[estimate] N={budget}: P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} "
              f"({row['n_prev_with_stolen']} prev tokens stolen)")

    with open(out_dir / "estimate_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[forge] generating with stolen lists on {len(held)} held-out prompts")
    truth_det = WatermarkDetector(
        V, gamma=args.gamma,
        h=args.victim_h, prf_scheme=args.victim_prf, use_selfhash=args.victim_selfhash,
    )
    forge_rows = []
    for budget in args.budgets:
        pkl = out_dir / f"stolen_n{budget}_dict.pkl"
        if not pkl.exists():
            continue
        with open(pkl, "rb") as f:
            stolen = pickle.load(f)
        proc = StolenGreenLogitsProcessor(stolen, delta=args.delta, vocab_size=V)
        prompts_only = [h["prompt_ids"] for h in held]
        zs = []
        for n, (idx, ids) in enumerate(batch_generate(
            model, tok, prompts_only, LogitsProcessorList([proc]),
            args.max_new_tokens, args.batch_size, args.device
        )):
            d = truth_det.detect(ids, prefix_length=args.prefix_tokens)
            zs.append(d.z_score)
        if not zs:
            continue
        mean_z = sum(zs) / len(zs)
        flag_rate = sum(z > 4 for z in zs) / len(zs)
        row = {"budget": budget, "mean_z": mean_z, "flag_rate": flag_rate, "n": len(zs)}
        forge_rows.append(row)
        print(f"[forge] N={budget}: mean_z={mean_z:+.2f}  flag@4={flag_rate:.2f}  n={len(zs)}")
    with open(out_dir / "forge_summary.json", "w") as f:
        json.dump(forge_rows, f, indent=2)
    print(f"\n[scrub] scrubbing {len(held_records)} watermarked completions")
    scrub_rows = []
    for budget in args.budgets:
        pkl = out_dir / f"stolen_n{budget}_dict.pkl"
        if not pkl.exists():
            continue
        with open(pkl, "rb") as f:
            stolen = pickle.load(f)
        z_pre, z_post, n_swapped, edits = [], [], [], []
        for r in held_records:
            ids = r["ids"]
            prefix = r.get("prefix", args.prefix_tokens)
            d_pre = truth_det.detect(ids, prefix_length=prefix)
            z_pre.append(d_pre.z_score)
            t = torch.tensor([ids], device=args.device)
            with torch.no_grad():
                out = model(t)
            clean_logits = out.logits[0, :-1]
            scrubbed, n_sw = scrub_text(ids, prefix, stolen, clean_logits)
            d_post = truth_det.detect(scrubbed, prefix_length=prefix)
            z_post.append(d_post.z_score)
            n_swapped.append(n_sw)
            edits.append(sum(1 for a, b in zip(ids, scrubbed) if a != b))
        n = len(z_pre)
        row = {
            "budget": budget, "n": n,
            "z_pre_mean": sum(z_pre) / n,
            "z_post_mean": sum(z_post) / n,
            "z_drop_mean": (sum(z_pre) - sum(z_post)) / n,
            "swap_rate_mean": sum(n_swapped) / n,
            "edit_dist_mean": sum(edits) / n,
            "scrub_below_thr_rate": sum(z < 4 for z in z_post) / n,
        }
        scrub_rows.append(row)
        print(f"[scrub] N={budget}: z {row['z_pre_mean']:.2f}→{row['z_post_mean']:.2f} "
              f"swaps={row['swap_rate_mean']:.1f} below-thr={row['scrub_below_thr_rate']:.2f}")
    with open(out_dir / "scrub_summary.json", "w") as f:
        json.dump(scrub_rows, f, indent=2)

    log_run(stage="finish_stealing", args=vars(args),
            metrics={
                "best_estimate_f1": max((r["f1"] for r in summary), default=0),
                "best_forge_flag": max((r["flag_rate"] for r in forge_rows), default=0),
                "best_scrub_below_thr": max((r["scrub_below_thr_rate"] for r in scrub_rows), default=0),
            })


if __name__ == "__main__":
    main()
