"""Evaluation: z-score, AUROC, perplexity over all generations.

Usage:
    python code/eval.py --gen-dir results/generations --oracle facebook/opt-2.7b \\
        --out results/eval.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from journal import log_run
from watermark import WatermarkDetector


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gen-dir", default="results/generations")
    p.add_argument("--oracle", default="facebook/opt-2.7b",
                   help="Perplexity oracle model. Set to '' to skip PPL.")
    p.add_argument("--out", default="results/eval.parquet")
    p.add_argument("--z-threshold", type=float, default=4.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def compute_perplexity(
    model, tokenizer, ids: list[int], device: str, prefix_length: int = 0
) -> float:
    """Perplexity of the suffix tokens[prefix_length:] conditioned on the prompt.

    Feeds the full sequence to the oracle so the suffix has correct context, then
    masks the prompt positions in the labels so loss is averaged only over the
    suffix tokens.
    """
    if len(ids) < prefix_length + 2:
        return float("nan")
    t = torch.tensor([ids], device=device)
    labels = t.clone()
    if prefix_length > 0:
        labels[:, :prefix_length] = -100  # ignore prompt cross-entropy
    out = model(t, labels=labels)
    return float(torch.exp(out.loss).item())


def truncate_at_first_eos(ids: list[int], eos_id: int, prefix_length: int) -> list[int]:
    """Drop trailing pad tokens (model uses eos as pad). Keep prompt + suffix
    up to and including the first EOS. If no EOS in suffix, return as-is."""
    for i in range(prefix_length, len(ids)):
        if ids[i] == eos_id:
            return list(ids[: i + 1])
    return list(ids)


def main():
    import time
    t0 = time.time()
    args = parse_args()
    gen_dir = Path(args.gen_dir)
    files = sorted(gen_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"No .jsonl files in {gen_dir}")

    oracle_model = oracle_tok = None
    if args.oracle:
        print(f"[load] perplexity oracle: {args.oracle}")
        oracle_tok = AutoTokenizer.from_pretrained(args.oracle)
        oracle_model = AutoModelForCausalLM.from_pretrained(
            args.oracle, torch_dtype=torch.float16
        ).to(args.device).eval()

    rows = []
    for fp in files:
        print(f"[eval] {fp.name}")
        # Detector vocab size and gamma must match generation
        with open(fp) as f:
            first = json.loads(f.readline())
        cfg = first["config"]
        # CRITICAL: must use model.config.vocab_size (lm_head output size),
        # NOT len(tokenizer) — they can differ due to vocab padding.
        gen_tok = AutoTokenizer.from_pretrained(cfg["model"])
        vocab_size = AutoConfig.from_pretrained(cfg["model"]).vocab_size
        det = WatermarkDetector(
            vocab_size=vocab_size,
            gamma=cfg["gamma"],
            z_threshold=args.z_threshold,
        )

        zs_wm, zs_base, ppls_wm, ppls_base = [], [], [], []
        eos_id = gen_tok.eos_token_id
        with open(fp) as f:
            for line in f:
                rec = json.loads(line)
                prefix_len = len(rec["prompt_ids"])

                # Truncate trailing pad/eos before any analysis.
                wm_ids = truncate_at_first_eos(rec["wm_ids"], eos_id, prefix_len)
                base_ids = (
                    truncate_at_first_eos(rec["base_ids"], eos_id, prefix_len)
                    if "base_ids" in rec else None
                )

                # detect watermarked
                d = det.detect(wm_ids, prefix_length=prefix_len)
                zs_wm.append(d.z_score)

                # detect baseline (negative class for AUROC)
                if base_ids is not None:
                    d0 = det.detect(base_ids, prefix_length=prefix_len)
                    zs_base.append(d0.z_score)

                # perplexity — full sequence with prompt context, prompt loss masked
                if oracle_model is not None:
                    ppls_wm.append(compute_perplexity(
                        oracle_model, oracle_tok, wm_ids, args.device, prefix_length=prefix_len
                    ))
                    if base_ids is not None:
                        ppls_base.append(compute_perplexity(
                            oracle_model, oracle_tok, base_ids, args.device, prefix_length=prefix_len
                        ))

        # AUROC: positive=watermarked (z high), negative=baseline (z near 0)
        auroc = float("nan")
        if zs_base:
            y = [1] * len(zs_wm) + [0] * len(zs_base)
            scores = zs_wm + zs_base
            auroc = roc_auc_score(y, scores)

        n = len(zs_wm)
        tpr = sum(z > args.z_threshold for z in zs_wm) / n if n else 0.0
        fpr = sum(z > args.z_threshold for z in zs_base) / len(zs_base) if zs_base else float("nan")

        rows.append(
            {
                "config_file": fp.name,
                "model": cfg["model"],
                "delta": cfg["delta"],
                "gamma": cfg["gamma"],
                "sampling": cfg["sampling"],
                "n": n,
                "z_wm_mean": sum(zs_wm) / n if n else 0,
                "z_base_mean": sum(zs_base) / len(zs_base) if zs_base else float("nan"),
                "tpr_at_thr": tpr,
                "fpr_at_thr": fpr,
                "fnr_at_thr": 1 - tpr,
                "auroc": auroc,
                "ppl_wm_mean": float(np.nanmean(ppls_wm)) if ppls_wm else float("nan"),
                "ppl_base_mean": float(np.nanmean(ppls_base)) if ppls_base else float("nan"),
            }
        )

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out)
    print(df.to_string(index=False))
    print(f"\n[done] wrote {args.out}")

    headline = df[(df.delta == 2) & (df.gamma == 0.25) & (df.sampling == "multinomial")]
    metrics = {"n_configs": len(df)}
    if not headline.empty:
        r = headline.iloc[0]
        metrics.update({
            "tpr@d2g0.25": float(r["tpr_at_thr"]),
            "auroc@d2g0.25": float(r["auroc"]),
            "ppl_wm@d2g0.25": float(r["ppl_wm_mean"]),
        })
    log_run(stage="eval", args=vars(args), metrics=metrics, wall_seconds=time.time() - t0)


if __name__ == "__main__":
    main()
