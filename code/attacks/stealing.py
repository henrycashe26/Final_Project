"""Watermark stealing (Jovanović, Staab, Vechev, ICML 2024 — arxiv 2402.19361).

Given black-box query access to a KGW-watermarked LM, reconstruct the
prev-token-conditioned green list well enough to:
  (a) FORGE: bias an unrelated LM's logits to make its text watermarked-looking
  (b) SCRUB: swap green tokens in real watermarked text to drop z below threshold

Algorithm:
  For each prev_token p observed in queries, count next-token frequencies under
  watermarked vs unwatermarked generations. Greenness score
      g(t | p) = log( P(t | p, WM) / P(t | p, base) )
  with Laplace smoothing. Top-γ|V| tokens by g per p are the stolen green list.
"""
from __future__ import annotations

import json
import math
import pickle
from collections import Counter
from pathlib import Path

DEFAULT_SMOOTHING = 0.1  # 0.5 over-smooths at low counts


class GreenlistStealer:
    """Estimates per-prev-token green-list membership from query corpora."""

    def __init__(self, vocab_size: int, gamma: float = 0.25, smoothing: float = DEFAULT_SMOOTHING):
        self.V = vocab_size
        self.gamma = gamma
        self.alpha = smoothing
        self.greenlist_size = int(vocab_size * gamma)
        # prev_token -> Counter[next_token]
        self.wm_counts: dict[int, Counter] = {}
        self.base_counts: dict[int, Counter] = {}
    def update(self, token_ids: list[int], is_watermarked: bool, start: int = 0) -> None:
        """Increment bigram counts for tokens[start:]. Each (prev, curr) pair
        with prev = tokens[i-1], curr = tokens[i] for i >= max(start, 1)."""
        target = self.wm_counts if is_watermarked else self.base_counts
        i_start = max(start, 1)
        for i in range(i_start, len(token_ids)):
            p, t = int(token_ids[i - 1]), int(token_ids[i])
            target.setdefault(p, Counter())[t] += 1

    def update_from_jsonl(self, path: str | Path, key: str, prefix_key: str = "prompt_ids") -> int:
        """Iterate jsonl with records containing `key` (token list) and
        `prefix_key` (prompt prefix length). Returns # records consumed."""
        is_wm = key.startswith("wm")
        n = 0
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                if key not in rec:
                    continue
                ids = rec[key]
                prefix = len(rec[prefix_key])
                self.update(ids, is_watermarked=is_wm, start=prefix)
                n += 1
        return n
    def score(self, prev_token: int, curr_token: int) -> float:
        """Greenness score = log P(t|p, WM) − log P(t|p, base) with Laplace."""
        wm_p = self.wm_counts.get(prev_token)
        base_p = self.base_counts.get(prev_token)
        if not wm_p:
            return 0.0
        wm_total = sum(wm_p.values())
        wm_prob = (wm_p.get(curr_token, 0) + self.alpha) / (wm_total + self.alpha * self.V)
        if base_p:
            base_total = sum(base_p.values())
            base_prob = (base_p.get(curr_token, 0) + self.alpha) / (base_total + self.alpha * self.V)
        else:
            base_prob = 1.0 / self.V  # uniform prior
        return math.log(wm_prob) - math.log(base_prob)

    def stolen_greenlist(self, prev_token: int, positive_only: bool = True) -> set[int] | None:
        """Top-γ|V| candidate green tokens for `prev_token`.
        Only scores tokens we actually saw after prev in the WM corpus —
        a realistic constraint (we have no info on unseen tokens).

        positive_only: if True, only keep tokens with score > 0 (audit suggested
        making this optional; default keeps the conservative "WM-leaning" filter).
        Returns None if we have no data on this prev_token."""
        wm_p = self.wm_counts.get(prev_token)
        if not wm_p:
            return None
        candidates = list(wm_p.keys())
        scored = [(t, self.score(prev_token, t)) for t in candidates]
        scored.sort(key=lambda x: -x[1])
        cutoff = min(self.greenlist_size, len(scored))
        if positive_only:
            return {t for t, s in scored[:cutoff] if s > 0}
        return {t for t, _ in scored[:cutoff]}

    def all_stolen(self, positive_only: bool = True) -> dict[int, set[int]]:
        """Build the full prev_token → stolen_green dict for forge/scrub."""
        out = {}
        for p in self.wm_counts:
            g = self.stolen_greenlist(p, positive_only=positive_only)
            if g:
                out[p] = g
        return out
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "V": self.V,
                    "gamma": self.gamma,
                    "alpha": self.alpha,
                    "wm_counts": {k: dict(v) for k, v in self.wm_counts.items()},
                    "base_counts": {k: dict(v) for k, v in self.base_counts.items()},
                },
                f,
            )

    @classmethod
    def load(cls, path: str | Path) -> "GreenlistStealer":
        with open(path, "rb") as f:
            d = pickle.load(f)
        s = cls(d["V"], d["gamma"], d["alpha"])
        s.wm_counts = {k: Counter(v) for k, v in d["wm_counts"].items()}
        s.base_counts = {k: Counter(v) for k, v in d["base_counts"].items()}
        return s
def evaluate_against_truth(
    stolen: dict[int, set[int]],
    true_processor,  # WatermarkLogitsProcessor — has _greenlist_for(prev)
    prev_tokens: list[int] | None = None,
) -> dict:
    """Compare stolen green list to the ground-truth green list per prev_token.

    Returns precision (fraction of stolen tokens that are truly green),
    recall (fraction of true green tokens we recovered), and F1, averaged
    over the prev_tokens we have stolen estimates for.
    """
    if prev_tokens is None:
        prev_tokens = list(stolen.keys())
    precs, recs = [], []
    for p in prev_tokens:
        if p not in stolen:
            continue
        # New API: _greenlist_for takes (context, candidate). For h=1 victims
        # this is equivalent to the old single-int signature.
        try:
            true_green = set(true_processor._greenlist_for((p,)).tolist())
        except (TypeError, AttributeError):
            true_green = set(true_processor._greenlist_for(p).tolist())
        pred = stolen[p]
        if not pred or not true_green:
            continue
        tp = len(pred & true_green)
        precs.append(tp / max(1, len(pred)))
        recs.append(tp / max(1, len(true_green)))
    if not precs:
        return {"n_prev_tokens": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    p = sum(precs) / len(precs)
    r = sum(recs) / len(recs)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"n_prev_tokens": len(precs), "precision": p, "recall": r, "f1": f1}
