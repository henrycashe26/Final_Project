"""Generate watermarked + unwatermarked completions over a sweep of (delta, gamma).

Usage:
    python code/generate.py --model facebook/opt-1.3b --delta 2.0 --gamma 0.25 \\
        --n-prompts 500 --max-new-tokens 200 --out results/generations/d2.0_g0.25.jsonl

Designed for one (delta, gamma, sampling) per invocation so the launch script can
loop and checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
)

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_c4_prompts
from journal import log_run
from watermark import WatermarkLogitsProcessor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-1.3b")
    p.add_argument("--delta", type=float, default=2.0)
    p.add_argument("--gamma", type=float, default=0.25)
    p.add_argument("--sampling", choices=["multinomial", "beam"], default="multinomial")
    p.add_argument("--num-beams", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--n-prompts", type=int, default=500)
    p.add_argument("--prefix-tokens", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--prompt-cache", default="results/cache/c4_prompts.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    p.add_argument("--also-unwatermarked", action="store_true",
                   help="Also generate the unwatermarked baseline alongside")
    return p.parse_args()


def dtype_of(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def generate_one(model, tokenizer, prompt_ids, args, processors):
    input_ids = torch.tensor([prompt_ids], device=args.device)
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=(args.sampling == "multinomial"),
        temperature=args.temperature if args.sampling == "multinomial" else 1.0,
        num_beams=args.num_beams if args.sampling == "beam" else 1,
        logits_processor=processors,
        pad_token_id=tokenizer.eos_token_id,
    )
    with torch.no_grad():
        out = model.generate(input_ids, **gen_kwargs)
    return out[0].tolist()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[load] tokenizer + model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype_of(args.dtype)
    ).to(args.device).eval()

    print(f"[data] loading {args.n_prompts} C4 prompts (cache={args.prompt_cache})")
    prompts = load_c4_prompts(
        tokenizer,
        n_prompts=args.n_prompts,
        prefix_tokens=args.prefix_tokens,
        min_completion_tokens=args.max_new_tokens,
        cache_path=args.prompt_cache,
        seed=args.seed,
    )

    wm_proc = WatermarkLogitsProcessor(
        vocab_size=model.config.vocab_size,
        gamma=args.gamma,
        delta=args.delta,
        device=args.device,
    )
    wm_processors = LogitsProcessorList([wm_proc])
    base_processors = LogitsProcessorList([])

    t0 = time.time()
    with open(out_path, "w") as f:
        for i, p in enumerate(prompts):
            t_p = time.time()
            wm_ids = generate_one(model, tokenizer, p["prompt_ids"], args, wm_processors)
            t_wm = time.time() - t_p
            rec = {
                "idx": i,
                "prompt_ids": p["prompt_ids"],
                "prompt_text": p["prompt_text"],
                "wm_ids": wm_ids,
                "wm_text": tokenizer.decode(wm_ids[len(p["prompt_ids"]):]),
                "config": {
                    "model": args.model,
                    "delta": args.delta,
                    "gamma": args.gamma,
                    "sampling": args.sampling,
                    "num_beams": args.num_beams,
                    "temperature": args.temperature,
                    "max_new_tokens": args.max_new_tokens,
                    "prefix_tokens": args.prefix_tokens,
                },
            }
            t_base = 0.0
            if args.also_unwatermarked:
                t_b = time.time()
                base_ids = generate_one(model, tokenizer, p["prompt_ids"], args, base_processors)
                t_base = time.time() - t_b
                rec["base_ids"] = base_ids
                rec["base_text"] = tokenizer.decode(base_ids[len(p["prompt_ids"]):])
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) <= 5 or (i + 1) % 25 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (len(prompts) - (i + 1)) / rate / 60
                print(
                    f"[gen] {i+1}/{len(prompts)} "
                    f"prompt={time.time()-t_p:.1f}s (wm={t_wm:.1f}s base={t_base:.1f}s) "
                    f"rate={rate:.2f} p/s ETA {eta:.1f} min cache={len(wm_proc._mask_cache)}",
                    flush=True,
                )

    wall = time.time() - t0
    print(f"[done] wrote {out_path} in {wall/60:.1f} min")
    log_run(
        stage="generate",
        args=vars(args),
        metrics={"n_prompts": len(prompts), "out": str(out_path)},
        wall_seconds=wall,
    )


if __name__ == "__main__":
    main()
