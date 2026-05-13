# T5-large span-replacement paraphrase attack (KGW §7.1).
# Splits each suffix into spans, masks an epsilon fraction with T5 sentinels,
# lets T5 fill the blanks, then re-runs detection on the patched text.

import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, T5ForConditionalGeneration, T5Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from journal import log_run
from watermark import WatermarkDetector


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gen-file", required=True)
    p.add_argument("--epsilon", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    p.add_argument("--span-len", type=int, default=5)
    p.add_argument("--t5-model", default="google-t5/t5-large")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-records", type=int, default=0,
                   help="0 = all records, else cap input rows")
    return p.parse_args()


def attack_one(text: str, t5_tok: T5Tokenizer, t5: T5ForConditionalGeneration,
               epsilon: float, span_len: int, device: str, rng: random.Random) -> str:
    words = text.split()
    n_spans = max(1, len(words) // span_len)
    spans = [words[i * span_len:(i + 1) * span_len] for i in range(n_spans)]
    if len(words) > n_spans * span_len:
        spans.append(words[n_spans * span_len:])

    n_replace = int(epsilon * len(spans))
    if n_replace == 0:
        return text

    replace_idxs = sorted(rng.sample(range(len(spans)), n_replace))
    # Build T5 input with sentinel tokens
    pieces = []
    sentinel_idx = 0
    for i, span in enumerate(spans):
        if i in replace_idxs:
            pieces.append(f"<extra_id_{sentinel_idx}>")
            sentinel_idx += 1
        else:
            pieces.append(" ".join(span))
    masked = " ".join(pieces)

    input_ids = t5_tok(masked, return_tensors="pt", truncation=True, max_length=512).input_ids.to(device)
    with torch.no_grad():
        out = t5.generate(input_ids, max_new_tokens=128, num_beams=4)
    fill_text = t5_tok.decode(out[0], skip_special_tokens=False)

    # Parse fills out of fill_text: looks like "<pad> <extra_id_0> X <extra_id_1> Y ..."
    fills = {}
    cur_id = None
    cur_buf: list[str] = []
    for tok in fill_text.split():
        if tok.startswith("<extra_id_") and tok.endswith(">"):
            if cur_id is not None:
                fills[cur_id] = " ".join(cur_buf).strip()
            cur_id = int(tok[len("<extra_id_"):-1])
            cur_buf = []
        elif tok in ("<pad>", "</s>"):
            continue
        else:
            cur_buf.append(tok)
    if cur_id is not None and cur_id not in fills:
        fills[cur_id] = " ".join(cur_buf).strip()

    # Substitute back
    sentinel_idx = 0
    out_pieces = []
    for i, span in enumerate(spans):
        if i in replace_idxs:
            out_pieces.append(fills.get(sentinel_idx, " ".join(span)))
            sentinel_idx += 1
        else:
            out_pieces.append(" ".join(span))
    return " ".join(out_pieces)


def main():
    import time
    t0 = time.time()
    args = parse_args()
    rng = random.Random(args.seed)

    print(f"[load] T5: {args.t5_model}")
    t5_tok = T5Tokenizer.from_pretrained(args.t5_model)
    t5 = T5ForConditionalGeneration.from_pretrained(
        args.t5_model, torch_dtype=torch.float16
    ).to(args.device).eval()

    # Get gen-side tokenizer + detector
    with open(args.gen_file) as f:
        first = json.loads(f.readline())
    cfg = first["config"]
    gen_tok = AutoTokenizer.from_pretrained(cfg["model"])
    vocab_size = AutoConfig.from_pretrained(cfg["model"]).vocab_size
    det = WatermarkDetector(vocab_size=vocab_size, gamma=cfg["gamma"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.gen_file) as fin, open(args.out, "w") as fout:
        for i, line in enumerate(fin):
            if args.max_records and i >= args.max_records:
                break
            rec = json.loads(line)
            prefix_len = len(rec["prompt_ids"])
            # Decode without special tokens to avoid literal "</s>" leaking into the
            # paraphrased text and retokenizing as multiple tokens.
            wm_suffix = gen_tok.decode(rec["wm_ids"][prefix_len:], skip_special_tokens=True)

            # Round-trip baseline: detect on the *un-attacked* suffix after
            # decode→encode, so any retokenization noise is shared with attacks
            # and the reported drop reflects only the attack effect.
            roundtrip_ids = rec["prompt_ids"] + gen_tok.encode(wm_suffix, add_special_tokens=False)
            z_roundtrip = det.detect(roundtrip_ids, prefix_length=prefix_len).z_score
            z_raw = det.detect(rec["wm_ids"], prefix_length=prefix_len).z_score

            attacked = {}
            for eps in args.epsilon:
                paraphrased = attack_one(wm_suffix, t5_tok, t5, eps, args.span_len, args.device, rng)
                attacked_ids = rec["prompt_ids"] + gen_tok.encode(paraphrased, add_special_tokens=False)
                d = det.detect(attacked_ids, prefix_length=prefix_len)
                attacked[str(eps)] = {"text": paraphrased, **d.as_dict()}
            out_rec = {
                "idx": rec["idx"],
                "config": cfg,
                "z_wm_raw": z_raw,                # raw watermarked z (no roundtrip)
                "z_wm_roundtrip": z_roundtrip,    # decode→encode baseline (pure noise)
                "attacks": attacked,
            }
            fout.write(json.dumps(out_rec) + "\n")
    print(f"[done] wrote {args.out}")
    log_run(
        stage="attack_t5",
        args=vars(args),
        metrics={"epsilons": list(args.epsilon)},
        wall_seconds=time.time() - t0,
    )


if __name__ == "__main__":
    main()
