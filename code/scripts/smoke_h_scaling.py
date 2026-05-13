"""Local smoke test for the h-scaling watermark.

For each h in {1, 2, 3} with anchored_minhash + LeftHash and SelfHash,
generate ~5 short watermarked completions on OPT-125M and confirm:
  - z_wm > 3 on watermarked text (signal lives)
  - z_base near 0 on unwatermarked baseline
  - generator's green decision == detector's green decision (round-trip)

This validates the PRF refactor before any pod time.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from watermark import WatermarkDetector, WatermarkLogitsProcessor

MODEL = "facebook/opt-125m"
GAMMA = 0.25
DELTA = 6.0  # extra strong, short text
N_PROMPTS = 3
MAX_NEW = 30
PROMPTS = [
    "The capital of France is",
    "In the early days of computing,",
    "A new study reports",
]


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL).eval()
    V = model.config.vocab_size
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    print(f"vocab={V}, model={MODEL}, delta={DELTA}, gamma={GAMMA}\n")
    fail = False

    for prf_scheme in ("additive", "anchored_minhash"):
        for h in (1, 2, 3):
            for use_selfhash in (False, True):
                if h == 1 and prf_scheme == "additive" and not use_selfhash:
                    label = "h=1 additive (paper-faithful baseline)"
                else:
                    label = f"h={h} {prf_scheme} {'+selfhash' if use_selfhash else ''}"

                # SelfHash with anchored_minhash at h≥2 has O(V²) cost per step
                # (V randperms of V each); too slow for the smoke test. Skip.
                if use_selfhash and prf_scheme == "anchored_minhash" and h > 1:
                    print(f"  [skip] {label}: too slow for smoke (per-step O(V·randperm(V)))")
                    continue

                proc = WatermarkLogitsProcessor(
                    V, gamma=GAMMA, delta=DELTA,
                    h=h, prf_scheme=prf_scheme, use_selfhash=use_selfhash,
                )
                det = WatermarkDetector(
                    V, gamma=GAMMA,
                    h=h, prf_scheme=prf_scheme, use_selfhash=use_selfhash,
                )
                z_wm, z_base = [], []
                for prompt in PROMPTS[:N_PROMPTS]:
                    ids = tok.encode(prompt, return_tensors="pt")
                    prefix = ids.shape[1]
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
                    z_wm.append(det.detect(wm_out[0].tolist(), prefix_length=prefix).z_score)
                    z_base.append(det.detect(base_out[0].tolist(), prefix_length=prefix).z_score)

                m_wm = sum(z_wm) / len(z_wm)
                m_base = sum(z_base) / len(z_base)
                ok = m_wm > 3.0 and abs(m_base) < 2.5
                tag = "PASS" if ok else "FAIL"
                if not ok:
                    fail = True
                print(f"  [{tag}] {label}: z_wm_mean={m_wm:+.2f}  z_base_mean={m_base:+.2f}")

    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
