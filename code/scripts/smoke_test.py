"""Local smoke test: tiny model, 5 prompts, verify watermarked z >> baseline z.

Run before any RunPod work — if this fails, scaling up won't help.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from journal import log_run  # noqa: E402
from watermark import WatermarkLogitsProcessor, WatermarkDetector  # noqa: E402

MODEL = "facebook/opt-125m"
PROMPTS = [
    "The capital of France is",
    "In the early days of the internet,",
    "Researchers at MIT recently announced",
    "The recipe begins by combining",
    "Climate change is causing",
]
PREFIX_LEN = None  # set per-prompt
MAX_NEW = 60       # CPU-friendly; bump to 100+ on GPU
GAMMA = 0.25
DELTA = 4.0  # high to make signal obvious in 5 prompts


def main():
    import time
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[smoke] device={device} model={MODEL}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(device).eval()

    # CRITICAL: detector and processor must use the SAME vocab size,
    # which is the lm_head output size = model.config.vocab_size
    # (HF often pads vocab_size > len(tokenizer) for matmul efficiency).
    vocab_size = model.config.vocab_size
    proc = WatermarkLogitsProcessor(vocab_size=vocab_size, gamma=GAMMA, delta=DELTA, device=device)
    det = WatermarkDetector(vocab_size=vocab_size, gamma=GAMMA)

    z_wm, z_base = [], []
    for prompt in PROMPTS:
        ids = tok.encode(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            wm_out = model.generate(
                ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=1.0,
                logits_processor=LogitsProcessorList([proc]),
                pad_token_id=tok.eos_token_id,
            )
            base_out = model.generate(
                ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=1.0,
                pad_token_id=tok.eos_token_id,
            )
        prefix = ids.shape[1]
        wm_ids = wm_out[0].tolist()
        base_ids = base_out[0].tolist()
        zw = det.detect(wm_ids, prefix_length=prefix).z_score
        zb = det.detect(base_ids, prefix_length=prefix).z_score
        z_wm.append(zw)
        z_base.append(zb)
        print(f"  prompt: {prompt!r:40s}  z_wm={zw:+.2f}  z_base={zb:+.2f}")

    avg_wm = sum(z_wm) / len(z_wm)
    avg_base = sum(z_base) / len(z_base)
    print(f"\n[smoke] mean z_wm={avg_wm:+.2f}  mean z_base={avg_base:+.2f}")
    passed = avg_wm > 4.0 and avg_base < 2.0
    log_run(
        stage="smoke_test",
        args={"model": MODEL, "delta": DELTA, "gamma": GAMMA, "n": len(PROMPTS)},
        metrics={"z_wm_mean": avg_wm, "z_base_mean": avg_base, "passed": passed},
        wall_seconds=time.time() - t0,
    )
    if passed:
        print("[smoke] PASS — watermark detected, baseline near null. Ready to scale up.")
        sys.exit(0)
    else:
        print("[smoke] FAIL — fix the watermark/detector before running on RunPod.")
        sys.exit(1)


if __name__ == "__main__":
    main()
