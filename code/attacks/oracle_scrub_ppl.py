# Oracle scrub: uses the TRUE green list to scrub watermarked completions, then
# measures the PPL hit under OPT-2.7B. Upper bound on z-suppression that any
# stealer-based scrub could match; lower bound on the PPL cost.

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "code"))
from journal import log_run
from watermark import WatermarkDetector, WatermarkLogitsProcessor


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gen-file", required=True)
    p.add_argument("--gen-model", default="facebook/opt-1.3b")
    p.add_argument("--oracle", default="facebook/opt-2.7b")
    p.add_argument("--gamma", type=float, default=0.25)
    p.add_argument("--max-records", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-dir", default="results/oracle_scrub")
    return p.parse_args()


@torch.no_grad()
def compute_ppl(model, ids: list[int], device: str, prefix_len: int) -> float:
    """PPL of the suffix conditioned on the prompt, prompt loss masked."""
    if len(ids) <= prefix_len + 1:
        return float("nan")
    t = torch.tensor([ids], device=device)
    labels = t.clone()
    labels[:, :prefix_len] = -100
    out = model(t, labels=labels)
    return float(torch.exp(out.loss).item())


def main():
    t0 = time.time()
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] gen tokenizer + clean model: {args.gen_model}")
    gen_tok = AutoTokenizer.from_pretrained(args.gen_model)
    clean_model = (
        AutoModelForCausalLM.from_pretrained(args.gen_model, torch_dtype=torch.float16)
        .to(args.device).eval()
    )
    V = clean_model.config.vocab_size
    eos_id = gen_tok.eos_token_id

    # Truth detector — uses the same secret key as the original generation
    det = WatermarkDetector(V, gamma=args.gamma)
    truth_proc = WatermarkLogitsProcessor(V, gamma=args.gamma, delta=0.0)  # delta=0 just for green-list query
    scrubbed_path = out_dir / "scrubbed.jsonl"
    print(f"[scrub] reading {args.gen_file}")
    with open(args.gen_file) as f, open(scrubbed_path, "w") as fout:
        n = 0
        for line in f:
            if n >= args.max_records:
                break
            rec = json.loads(line)
            prefix = len(rec["prompt_ids"])
            wm_ids = rec["wm_ids"]
            # Truncate at first EOS in suffix (consistent with eval.py)
            for i in range(prefix, len(wm_ids)):
                if wm_ids[i] == eos_id:
                    wm_ids = wm_ids[: i + 1]
                    break
            if len(wm_ids) < prefix + 5:
                continue

            # Pre-scrub z
            z_pre = det.detect(wm_ids, prefix_length=prefix).z_score

            # Get clean-LM logits at every position via one forward pass
            t = torch.tensor([wm_ids], device=args.device)
            with torch.no_grad():
                out = clean_model(t)
            clean_logits = out.logits[0, :-1]  # logits[i] predicts token at i+1

            # Walk the suffix; if curr is TRULY green, swap with argmax non-green
            scrubbed = list(wm_ids)
            n_swap = 0
            for i in range(prefix, len(wm_ids)):
                prev = wm_ids[i - 1]
                curr = wm_ids[i]
                # Compute true green list at this prev
                green_ids = truth_proc._greenlist_for((prev,)).tolist()
                if curr not in green_ids:
                    continue
                # Mask green tokens in clean logits, take argmax of remainder
                logits = clean_logits[i - 1].clone()
                green_t = torch.tensor(green_ids, dtype=torch.long, device=args.device)
                logits.index_fill_(0, green_t, -float("inf"))
                new_tok = int(torch.argmax(logits).item())
                if new_tok != curr:
                    scrubbed[i] = new_tok
                    n_swap += 1

            z_post = det.detect(scrubbed, prefix_length=prefix).z_score
            edit = sum(1 for a, b in zip(wm_ids, scrubbed) if a != b)
            fout.write(json.dumps({
                "idx": rec.get("idx", n),
                "prefix": prefix,
                "wm_ids": wm_ids,
                "scrubbed_ids": scrubbed,
                "z_pre": z_pre,
                "z_post": z_post,
                "n_swap": n_swap,
                "edit_dist": edit,
                "suffix_len": len(wm_ids) - prefix,
            }) + "\n")
            n += 1
            if n % 10 == 0:
                print(f"[scrub] {n}/{args.max_records}  z {z_pre:.2f}→{z_post:.2f}  swaps={n_swap}")

    print(f"[scrub] done — {n} records in {(time.time() - t0)/60:.1f} min")
    print(f"[ppl] loading oracle: {args.oracle}")
    oracle_tok = AutoTokenizer.from_pretrained(args.oracle)
    oracle = (
        AutoModelForCausalLM.from_pretrained(args.oracle, torch_dtype=torch.float16)
        .to(args.device).eval()
    )

    ppls_wm, ppls_scrub = [], []
    with open(scrubbed_path) as f:
        for line in f:
            r = json.loads(line)
            ppls_wm.append(compute_ppl(oracle, r["wm_ids"], args.device, r["prefix"]))
            ppls_scrub.append(compute_ppl(oracle, r["scrubbed_ids"], args.device, r["prefix"]))

    import numpy as np
    summary = {
        "n": n,
        "ppl_wm_mean": float(np.nanmean(ppls_wm)),
        "ppl_wm_median": float(np.nanmedian(ppls_wm)),
        "ppl_scrub_mean": float(np.nanmean(ppls_scrub)),
        "ppl_scrub_median": float(np.nanmedian(ppls_scrub)),
        "ppl_ratio_mean": float(np.nanmean(np.array(ppls_scrub) / np.array(ppls_wm))),
        "z_pre_mean": float(np.mean([json.loads(l)["z_pre"] for l in open(scrubbed_path)])),
        "z_post_mean": float(np.mean([json.loads(l)["z_post"] for l in open(scrubbed_path)])),
        "swap_rate_mean": float(np.mean([json.loads(l)["n_swap"] for l in open(scrubbed_path)])),
        "suffix_len_mean": float(np.mean([json.loads(l)["suffix_len"] for l in open(scrubbed_path)])),
        "oracle": args.oracle,
        "gen_model": args.gen_model,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Oracle Scrub + PPL Summary ===")
    for k, v in summary.items():
        print(f"  {k} = {v}")
    log_run(stage="oracle_scrub_ppl", args=vars(args), metrics=summary,
            wall_seconds=time.time() - t0)


if __name__ == "__main__":
    main()
