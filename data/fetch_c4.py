# Fetch 500 C4 realnewslike prompts and cache to results/cache/. License: ODC-BY.

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from transformers import AutoTokenizer
from data import load_c4_prompts


def main():
    tok = AutoTokenizer.from_pretrained("facebook/opt-1.3b")
    cache = ROOT / "results" / "cache" / "c4_prompts.jsonl"
    prompts = load_c4_prompts(tok, n_prompts=500, cache_path=str(cache))
    print(f"cached {len(prompts)} prompts at {cache}")


if __name__ == "__main__":
    main()
