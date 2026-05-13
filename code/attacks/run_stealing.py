# Driver script for the stealing pipeline.
# Four stages: collect, estimate, forge, scrub. Use --stage to pick one, default runs all.

import argparse
import json
import os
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

# Put parent dirs on path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "code"))
from data import load_c4_prompts
from journal import log_run
from watermark import WatermarkDetector, WatermarkLogitsProcessor
from attacks.stealing import GreenlistStealer, evaluate_against_truth
from attacks.stealing_processors import StolenGreenLogitsProcessor, scrub_text


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["all", "collect", "estimate", "forge", "scrub"], default="all")
    p.add_argument("--model", default="facebook/opt-1.3b")
    p.add_argument("--delta", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=0.25)
    p.add_argument("--n-queries", type=int, default=20000,
                   help="Total watermarked queries to collect for stealing.")
    p.add_argument("--n-baseline", type=int, default=2000,
                   help="Unwatermarked queries for baseline distribution.")
    p.add_argument("--budgets", type=int, nargs="+", default=[1000, 5000, 20000],
                   help="Subsample sizes at which to evaluate stealing.")
    p.add_argument("--n-forge", type=int, default=50)
    p.add_argument("--n-scrub", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--prefix-tokens", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16,
                   help="Generation batch size — saturate the GPU.")
    p.add_argument("--out-dir", default="results/stealing")
    p.add_argument("--prompt-cache", default="results/cache/c4_prompts.jsonl")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--seed", type=int, default=1729)
    # h-scaling Phase 2 flags
    p.add_argument("--victim-h", type=int, default=1)
    p.add_argument("--victim-prf", choices=["additive", "anchored_minhash"], default="additive")
    p.add_argument("--victim-selfhash", action="store_true")
    return p.parse_args()


def dtype_of(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]
def load_model_tok(args):
    print(f"[load] {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype_of(args.dtype))
        .to(args.device).eval()
    )
    return model, tok


def batch_generate(model, tok, prompts, processors, max_new_tokens, batch_size, device):
    """Yield generated id lists prompt-by-prompt. Pads + masks within each batch."""
    pad_id = tok.pad_token_id
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        # left-pad so suffixes align right
        max_len = max(len(p["prompt_ids"]) for p in batch)
        input_ids, attn = [], []
        for p in batch:
            pid = p["prompt_ids"]
            pad_n = max_len - len(pid)
            input_ids.append([pad_id] * pad_n + pid)
            attn.append([0] * pad_n + [1] * len(pid))
        input_ids = torch.tensor(input_ids, device=device)
        attn = torch.tensor(attn, device=device)
        with torch.no_grad():
            out = model.generate(
                input_ids,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                pad_token_id=pad_id,
                logits_processor=processors,
            )
        for b_idx in range(out.shape[0]):
            ids = out[b_idx].tolist()
            # Strip left padding from prefix
            prompt_pad_n = max_len - len(batch[b_idx]["prompt_ids"])
            ids = ids[prompt_pad_n:]
            yield batch[b_idx]["idx"], ids
def stage_collect(args):
    """Generate N watermarked + M baseline completions to disk."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wm_path = out_dir / "wm_corpus.jsonl"
    base_path = out_dir / "base_corpus.jsonl"
    if wm_path.exists() and base_path.exists():
        print(f"[collect] both corpora exist; skipping. (rm to re-run)")
        return wm_path, base_path

    model, tok = load_model_tok(args)
    V = model.config.vocab_size
    n_total_needed = max(args.n_queries, args.n_forge + args.n_scrub + 100)

    print(f"[collect] loading {n_total_needed} prompts")
    prompts = load_c4_prompts(
        tok, n_prompts=n_total_needed, prefix_tokens=args.prefix_tokens,
        min_completion_tokens=args.max_new_tokens,
        cache_path=args.prompt_cache, seed=args.seed,
    )
    # Assert uniform prompt length so per-record `prefix` is correct.
    assert all(len(p["prompt_ids"]) == args.prefix_tokens for p in prompts), \
        "non-uniform prompt lengths — would corrupt per-record prefix indexing"
    for i, p in enumerate(prompts):
        p["idx"] = i

    # Watermarked corpus on first n_queries; baseline on the next n_baseline (held out)
    wm_prompts = prompts[: args.n_queries]
    base_prompts = prompts[args.n_queries : args.n_queries + args.n_baseline]
    held_out = prompts[args.n_queries + args.n_baseline :]
    held_path = out_dir / "held_out_prompts.json"
    with open(held_path, "w") as f:
        json.dump([{"idx": p["idx"], "prompt_ids": p["prompt_ids"]} for p in held_out[: args.n_forge + args.n_scrub]], f)

    wm_proc = WatermarkLogitsProcessor(
        V, gamma=args.gamma, delta=args.delta,
        h=args.victim_h, prf_scheme=args.victim_prf, use_selfhash=args.victim_selfhash,
        device=args.device,
    )
    procs_wm = LogitsProcessorList([wm_proc])
    procs_base = LogitsProcessorList([])

    torch.manual_seed(args.seed)
    print(f"[collect] {len(wm_prompts)} watermarked → {wm_path}")
    t0 = time.time()
    with open(wm_path, "w") as f:
        for n, (idx, ids) in enumerate(batch_generate(
            model, tok, wm_prompts, procs_wm, args.max_new_tokens, args.batch_size, args.device
        )):
            f.write(json.dumps({"idx": idx, "ids": ids, "prefix": args.prefix_tokens}) + "\n")
            if (n + 1) % 200 == 0:
                rate = (n + 1) / (time.time() - t0)
                eta = (len(wm_prompts) - (n + 1)) / rate / 60
                print(f"[collect-wm] {n+1}/{len(wm_prompts)} ({rate:.1f} q/s, ETA {eta:.1f} min)")

    torch.manual_seed(args.seed + 1)
    print(f"[collect] {len(base_prompts)} baseline → {base_path}")
    t0 = time.time()
    with open(base_path, "w") as f:
        for n, (idx, ids) in enumerate(batch_generate(
            model, tok, base_prompts, procs_base, args.max_new_tokens, args.batch_size, args.device
        )):
            f.write(json.dumps({"idx": idx, "ids": ids, "prefix": args.prefix_tokens}) + "\n")
            if (n + 1) % 200 == 0:
                rate = (n + 1) / (time.time() - t0)
                eta = (len(base_prompts) - (n + 1)) / rate / 60
                print(f"[collect-base] {n+1}/{len(base_prompts)} ({rate:.1f} q/s, ETA {eta:.1f} min)")

    log_run(stage="steal_collect", args=vars(args),
            metrics={"n_wm": len(wm_prompts), "n_base": len(base_prompts)},
            wall_seconds=time.time() - t0)
    return wm_path, base_path


def stage_estimate(args):
    """Build stolen lists at multiple query budgets; eval vs truth."""
    out_dir = Path(args.out_dir)
    wm_path = out_dir / "wm_corpus.jsonl"
    base_path = out_dir / "base_corpus.jsonl"
    if not wm_path.exists():
        raise SystemExit("Run collect stage first.")

    print(f"[estimate] loading clean processor for truth")
    cfg = AutoConfig.from_pretrained(args.model)
    V = cfg.vocab_size
    truth_proc = WatermarkLogitsProcessor(
        V, gamma=args.gamma, delta=args.delta,
        h=args.victim_h, prf_scheme=args.victim_prf, use_selfhash=args.victim_selfhash,
    )

    # Load WM corpus (subsample later)
    print(f"[estimate] reading {wm_path}")
    wm_records = []
    with open(wm_path) as f:
        for line in f:
            wm_records.append(json.loads(line))
    print(f"[estimate] {len(wm_records)} WM records")

    # Load full baseline once (used at every budget)
    base_stealer_data = []
    with open(base_path) as f:
        for line in f:
            base_stealer_data.append(json.loads(line))
    print(f"[estimate] {len(base_stealer_data)} base records")

    summary = []
    for budget in args.budgets:
        if budget > len(wm_records):
            print(f"[estimate] skip budget={budget}: only {len(wm_records)} WM records available")
            continue
        sub = wm_records[:budget]
        s = GreenlistStealer(V, gamma=args.gamma)
        for r in sub:
            s.update(r["ids"], is_watermarked=True, start=r.get("prefix", 0))
        for r in base_stealer_data:
            s.update(r["ids"], is_watermarked=False, start=r.get("prefix", 0))

        stolen = s.all_stolen()
        # Evaluate on the most-frequent prev_tokens
        prev_freq = sorted(((p, sum(c.values())) for p, c in s.wm_counts.items()), key=lambda x: -x[1])
        top_prev = [p for p, _ in prev_freq[:500]]
        eval_metrics = evaluate_against_truth(stolen, truth_proc, prev_tokens=top_prev)

        s.save(out_dir / f"stolen_n{budget}.pkl")
        with open(out_dir / f"stolen_n{budget}_dict.pkl", "wb") as f:
            import pickle
            pickle.dump(stolen, f)

        row = {"budget": budget, "n_prev_with_stolen": len(stolen), **eval_metrics}
        summary.append(row)
        print(f"[estimate] N={budget}: {row}")

    with open(out_dir / "estimate_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log_run(stage="steal_estimate", args=vars(args),
            metrics={"n_budgets": len(summary), "best_f1": max((r["f1"] for r in summary), default=0)})
    return summary


def stage_forge(args):
    """Generate text using stolen list, run TRUE detector."""
    out_dir = Path(args.out_dir)
    held_path = out_dir / "held_out_prompts.json"
    if not held_path.exists():
        raise SystemExit("collect stage missing held-out prompts")
    with open(held_path) as f:
        held = json.load(f)[: args.n_forge]

    model, tok = load_model_tok(args)
    V = model.config.vocab_size
    truth_det = WatermarkDetector(V, gamma=args.gamma)

    rows = []
    for budget in args.budgets:
        pkl = out_dir / f"stolen_n{budget}_dict.pkl"
        if not pkl.exists():
            continue
        import pickle
        with open(pkl, "rb") as f:
            stolen = pickle.load(f)
        proc = StolenGreenLogitsProcessor(stolen, delta=args.delta, vocab_size=V)
        procs = LogitsProcessorList([proc])

        for p in held:
            p["idx"] = p.get("idx", 0)
        zs = []
        for n, (idx, ids) in enumerate(batch_generate(
            model, tok, held, procs, args.max_new_tokens, args.batch_size, args.device
        )):
            d = truth_det.detect(ids, prefix_length=args.prefix_tokens)
            zs.append(d.z_score)
        mean_z = sum(zs) / len(zs)
        flag_rate = sum(z > 4 for z in zs) / len(zs)
        row = {"budget": budget, "mean_z": mean_z, "flag_rate": flag_rate, "n": len(zs)}
        rows.append(row)
        print(f"[forge] N={budget}: mean_z={mean_z:+.2f}  flag@4={flag_rate:.2f}")

    with open(out_dir / "forge_summary.json", "w") as f:
        json.dump(rows, f, indent=2)
    log_run(stage="steal_forge", args=vars(args),
            metrics={"best_flag_rate": max((r["flag_rate"] for r in rows), default=0)})
    return rows


def stage_scrub(args):
    """Take held-out WM completions, scrub green tokens, re-detect."""
    out_dir = Path(args.out_dir)
    wm_path = out_dir / "wm_corpus.jsonl"
    if not wm_path.exists():
        raise SystemExit("collect stage missing")
    # Use the LAST n_scrub WM records (not used for stealing if budget < n_queries)
    wm_records = []
    with open(wm_path) as f:
        for line in f:
            wm_records.append(json.loads(line))
    targets = wm_records[-args.n_scrub:]

    model, tok = load_model_tok(args)
    V = model.config.vocab_size
    truth_det = WatermarkDetector(V, gamma=args.gamma)

    rows = []
    for budget in args.budgets:
        pkl = out_dir / f"stolen_n{budget}_dict.pkl"
        if not pkl.exists():
            continue
        import pickle
        with open(pkl, "rb") as f:
            stolen = pickle.load(f)

        z_pre, z_post, edit_dists = [], [], []
        n_swapped = []
        for r in targets:
            ids = r["ids"]
            prefix = r.get("prefix", 0)
            d_pre = truth_det.detect(ids, prefix_length=prefix)
            z_pre.append(d_pre.z_score)
            # One forward pass on the WM ids (clean — no logits processor)
            t = torch.tensor([ids], device=args.device)
            with torch.no_grad():
                out = model(t)
            clean_logits = out.logits[0, :-1]  # predict each next token
            scrubbed, n_sw = scrub_text(ids, prefix, stolen, clean_logits)
            d_post = truth_det.detect(scrubbed, prefix_length=prefix)
            z_post.append(d_post.z_score)
            n_swapped.append(n_sw)
            edit_dists.append(sum(1 for a, b in zip(ids, scrubbed) if a != b))

        n = len(z_pre)
        row = {
            "budget": budget,
            "n": n,
            "z_pre_mean": sum(z_pre) / n,
            "z_post_mean": sum(z_post) / n,
            "z_drop_mean": (sum(z_pre) - sum(z_post)) / n,
            "swap_rate_mean": sum(n_swapped) / n,
            "edit_dist_mean": sum(edit_dists) / n,
            "scrub_below_thr_rate": sum(z < 4 for z in z_post) / n,
        }
        rows.append(row)
        print(f"[scrub] N={budget}: z {row['z_pre_mean']:.2f}→{row['z_post_mean']:.2f}  swaps={row['swap_rate_mean']:.1f}  below-thr={row['scrub_below_thr_rate']:.2f}")

    with open(out_dir / "scrub_summary.json", "w") as f:
        json.dump(rows, f, indent=2)
    log_run(stage="steal_scrub", args=vars(args),
            metrics={"best_scrub_rate": max((r["scrub_below_thr_rate"] for r in rows), default=0)})
    return rows


def main():
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "collect"):
        stage_collect(args)
    if args.stage in ("all", "estimate"):
        stage_estimate(args)
    if args.stage in ("all", "forge"):
        stage_forge(args)
    if args.stage in ("all", "scrub"):
        stage_scrub(args)


if __name__ == "__main__":
    main()
