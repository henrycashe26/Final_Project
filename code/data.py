"""C4 prompt loader.

Streams allenai/c4 realnewslike validation, takes the first prefix_tokens
of each example as the prompt. Caches selected prompts to disk for repro.
"""
from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset
from transformers import PreTrainedTokenizer


def load_c4_prompts(
    tokenizer: PreTrainedTokenizer,
    n_prompts: int = 500,
    prefix_tokens: int = 50,
    min_completion_tokens: int = 200,
    cache_path: str | Path | None = None,
    seed: int = 1729,
) -> list[dict]:
    """Return a list of {prompt_text, prompt_ids, full_text, full_ids}."""
    cache_path = Path(cache_path) if cache_path else None
    if cache_path and cache_path.exists():
        with open(cache_path) as f:
            cached = [json.loads(line) for line in f]
        # Honor the n_prompts cap even when the cache was built bigger.
        return cached[:n_prompts]

    ds = load_dataset(
        "allenai/c4",
        "realnewslike",
        split="validation",
        streaming=True,
    )
    ds = ds.shuffle(seed=seed, buffer_size=10_000)

    prompts: list[dict] = []
    for ex in ds:
        text = ex["text"]
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < prefix_tokens + min_completion_tokens:
            continue
        prompt_ids = ids[:prefix_tokens]
        prompts.append(
            {
                "prompt_text": tokenizer.decode(prompt_ids),
                "prompt_ids": prompt_ids,
                "full_text": text,
                "full_ids": ids[: prefix_tokens + min_completion_tokens],
            }
        )
        if len(prompts) >= n_prompts:
            break

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            for p in prompts:
                f.write(json.dumps(p) + "\n")

    return prompts
