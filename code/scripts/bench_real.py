"""Quick benchmark — 5 real C4 prompts × 200 tokens with watermark."""
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

sys.path.insert(0, "code")
from watermark import WatermarkLogitsProcessor

tok = AutoTokenizer.from_pretrained("facebook/opt-1.3b")
model = (
    AutoModelForCausalLM.from_pretrained("facebook/opt-1.3b", torch_dtype=torch.float16)
    .to("cuda")
    .eval()
)
V = model.config.vocab_size
proc = WatermarkLogitsProcessor(V, gamma=0.25, delta=2.0)
procs = LogitsProcessorList([proc])

with open("results/cache/c4_prompts.jsonl") as f:
    prompts = [json.loads(l) for _, l in zip(range(5), f)]
mean_len = sum(len(p["prompt_ids"]) for p in prompts) / 5
print(f"loaded {len(prompts)} prompts, mean prompt len = {mean_len:.0f}")

# warmup
ids0 = torch.tensor([prompts[0]["prompt_ids"]], device="cuda")
with torch.no_grad():
    _ = model.generate(
        ids0, max_new_tokens=10, do_sample=True,
        pad_token_id=tok.eos_token_id, logits_processor=procs
    )
torch.cuda.synchronize()

t0 = time.time()
for i, p in enumerate(prompts):
    ids = torch.tensor([p["prompt_ids"]], device="cuda")
    with torch.no_grad():
        out = model.generate(
            ids, max_new_tokens=200, do_sample=True,
            pad_token_id=tok.eos_token_id, logits_processor=procs,
        )
    torch.cuda.synchronize()
    print(f"  prompt {i}: cumulative {time.time()-t0:.2f}s, cache={len(proc._mask_cache)}")

elapsed = time.time() - t0
print(f"5 WM prompts: {elapsed:.2f}s total ({200*5/elapsed:.0f} tok/s avg)")
