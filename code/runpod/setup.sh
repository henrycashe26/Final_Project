#!/usr/bin/env bash
# One-shot RunPod pod setup. Idempotent.
# Run on a fresh PyTorch 2.4 / CUDA 12.4 pod (community 4090 or A100).
set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/WaterMark}"
HF_HOME="${HF_HOME:-/workspace/hf_cache}"
mkdir -p "$HF_HOME"
export HF_HOME

echo "[setup] CUDA visible: $(nvidia-smi -L 2>/dev/null || echo none)"
echo "[setup] python: $(python3 --version)"

cd "$REPO_DIR"

echo "[setup] installing pip deps"
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt

echo "[setup] pre-fetching models into $HF_HOME"
python3 - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer, T5ForConditionalGeneration, T5Tokenizer
import torch
for m in ["facebook/opt-1.3b", "facebook/opt-2.7b"]:
    print(f"  -> {m}")
    AutoTokenizer.from_pretrained(m)
    AutoModelForCausalLM.from_pretrained(m, torch_dtype=torch.float16)
print("  -> google-t5/t5-large")
T5Tokenizer.from_pretrained("google-t5/t5-large")
T5ForConditionalGeneration.from_pretrained("google-t5/t5-large", torch_dtype=torch.float16)
PY

echo "[setup] pre-fetching C4 prompt cache"
python3 - <<'PY'
import sys; sys.path.insert(0, "code")
from transformers import AutoTokenizer
from data import load_c4_prompts
tok = AutoTokenizer.from_pretrained("facebook/opt-1.3b")
prompts = load_c4_prompts(tok, n_prompts=500, cache_path="results/cache/c4_prompts.jsonl")
print(f"  cached {len(prompts)} prompts")
PY

echo "[setup] running smoke test"
python3 code/scripts/smoke_test.py

echo "[setup] done. Run: bash code/runpod/launch_sweep.sh"
