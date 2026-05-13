"""KGW watermark detector with configurable PRF + context window h.

Mirrors the processor's seeding so that for any (context [, candidate]) the
detector reaches the same green-list decision the generator did.

Reports z-score plus exact-binomial p-value (Three Bricks 2308.00113).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from scipy.stats import binom, norm

from .prf import additive_prf, anchored_minhash_prf
from .processor import DEFAULT_HASH_KEY, SEED_MOD


@dataclass
class DetectionResult:
    T: int
    green_count: int
    z_score: float
    p_value_normal: float
    p_value_binomial: float
    flagged: bool

    def as_dict(self) -> dict:
        return {
            "T": self.T,
            "green_count": self.green_count,
            "z_score": self.z_score,
            "p_value_normal": self.p_value_normal,
            "p_value_binomial": self.p_value_binomial,
            "flagged": self.flagged,
        }


class WatermarkDetector:
    def __init__(
        self,
        vocab_size: int,
        gamma: float = 0.25,
        hash_key: int = DEFAULT_HASH_KEY,
        z_threshold: float = 4.0,
        h: int = 1,
        prf_scheme: str = "additive",
        use_selfhash: bool = False,
        device: str | torch.device = "cpu",
    ):
        self.vocab_size = vocab_size
        self.gamma = gamma
        self.hash_key = hash_key
        self.z_threshold = z_threshold
        self.h = h
        self.prf_scheme = prf_scheme
        self.use_selfhash = use_selfhash
        self.greenlist_size = int(vocab_size * gamma)
        self._rng = torch.Generator(device="cpu")

    def _seed(self, context: tuple[int, ...], candidate: int | None) -> int:
        if self.prf_scheme == "additive":
            return additive_prf(context, candidate, self.hash_key)
        return anchored_minhash_prf(context, candidate, self.hash_key)

    def _is_green(self, context: tuple[int, ...], candidate: int) -> bool:
        seed = self._seed(context, candidate if self.use_selfhash else None)
        self._rng.manual_seed(seed)
        perm = torch.randperm(self.vocab_size, generator=self._rng)
        green = perm[: self.greenlist_size]
        return bool((green == int(candidate)).any().item())

    def detect(self, tokens: list[int], prefix_length: int = 0) -> DetectionResult:
        """Score the suffix tokens[prefix_length:] under the watermark hypothesis.

        First scoreable position is i = max(prefix_length, h) so a full
        h-context is available."""
        start = max(prefix_length, self.h)
        if len(tokens) <= start:
            return DetectionResult(0, 0, 0.0, 1.0, 1.0, False)

        T = 0
        green_count = 0
        for i in range(start, len(tokens)):
            ctx = tuple(int(t) for t in tokens[i - self.h : i])
            if self._is_green(ctx, tokens[i]):
                green_count += 1
            T += 1

        expected = self.gamma * T
        var = T * self.gamma * (1 - self.gamma)
        z = (green_count - expected) / math.sqrt(var) if var > 0 else 0.0
        p_norm = float(norm.sf(z))
        p_binom = float(binom.sf(green_count - 1, T, self.gamma))
        flagged = z > self.z_threshold

        return DetectionResult(T, green_count, float(z), p_norm, p_binom, flagged)
