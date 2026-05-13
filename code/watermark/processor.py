# KGW watermark LogitsProcessor. h=1 is the original paper; h>=2 uses
# anchored-minhash from KGW v2 (arxiv 2306.04634).

from collections import OrderedDict

import torch
from transformers import LogitsProcessor

from .prf import additive_prf, anchored_minhash_prf

DEFAULT_HASH_KEY = 15485863  # mersenne prime, same as reference impl
SEED_MOD = 2**63 - 1


class WatermarkLogitsProcessor(LogitsProcessor):
    # CPU-only RNG: GPU randperm is non-reproducible across runs.
    # Don't swap the randperm-slice for a faster Bernoulli hack, it would not match literature.

    def __init__(
        self,
        vocab_size: int,
        gamma: float = 0.25,
        delta: float = 2.0,
        hash_key: int = DEFAULT_HASH_KEY,
        h: int = 1,
        prf_scheme: str = "additive",
        use_selfhash: bool = False,
        device: str | torch.device = "cpu",
        max_cache_size: int | None = None,
    ):
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        if delta < 0:
            raise ValueError(f"delta must be >= 0, got {delta}")
        if h < 1:
            raise ValueError(f"h must be >= 1, got {h}")
        if prf_scheme not in ("additive", "anchored_minhash"):
            raise ValueError(f"unknown prf_scheme: {prf_scheme}")

        self.vocab_size = vocab_size
        self.gamma = gamma
        self.delta = delta
        self.hash_key = hash_key
        self.h = h
        self.prf_scheme = prf_scheme
        self.use_selfhash = use_selfhash
        self.greenlist_size = int(vocab_size * gamma)
        # CPU RNG only — GPU randperm gives non-reproducible orderings across runs.
        self._rng = torch.Generator(device="cpu")
        # Mask cache. For LeftHash, key = context tuple. For SelfHash, the green
        # decision is per-(context, candidate), so we cache one bool[V] per
        # context, encoding "is each candidate green for this context?"
        # OrderedDict so we can LRU-evict at large vocab.
        self._mask_cache: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()
        self.max_cache_size = max_cache_size
    def _seed(self, context: tuple[int, ...], candidate: int | None) -> int:
        if self.prf_scheme == "additive":
            return additive_prf(context, candidate, self.hash_key)
        return anchored_minhash_prf(context, candidate, self.hash_key)
    def _greenlist_for(self, context: tuple[int, ...], candidate: int | None = None) -> torch.Tensor:
        """Indices on CPU. Used by detection / oracle scripts."""
        seed = self._seed(context, candidate)
        self._rng.manual_seed(seed)
        return torch.randperm(self.vocab_size, generator=self._rng)[: self.greenlist_size]

    def _green_mask_for_context(self, context: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Bool[V] mask. For LeftHash this is one mask per context. For SelfHash,
        we still build one mask per context — interpreted as "is each candidate
        c green if it were emitted at this step?" This requires evaluating the
        PRF V times (once per candidate). Slow but correct."""
        cached = self._mask_cache.get(context)
        if cached is not None and cached.device == device:
            self._mask_cache.move_to_end(context)
            return cached

        mask = torch.zeros(self.vocab_size, dtype=torch.bool, device="cpu")
        if self.use_selfhash:
            # Per-candidate evaluation. For each c, compute seed(context, c),
            # draw a randperm, and check if c is among the first γV indices.
            # This is O(V × randperm(V)) per step → expensive. Cache aggressively.
            for c in range(self.vocab_size):
                seed = self._seed(context, c)
                self._rng.manual_seed(seed)
                perm = torch.randperm(self.vocab_size, generator=self._rng)
                # c is green iff its rank in perm is < greenlist_size
                rank = (perm == c).nonzero(as_tuple=False)
                if rank.numel() > 0 and rank.item() < self.greenlist_size:
                    mask[c] = True
        else:
            # LeftHash: one randperm per context, slice top γV.
            ids = self._greenlist_for(context, candidate=None)
            mask[ids] = True

        mask = mask.to(device)
        self._mask_cache[context] = mask
        if self.max_cache_size is not None and len(self._mask_cache) > self.max_cache_size:
            self._mask_cache.popitem(last=False)
        return mask
    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if input_ids.shape[1] < self.h:
            return scores  # not enough context yet

        for b in range(input_ids.shape[0]):
            ctx = tuple(int(t) for t in input_ids[b, -self.h:].tolist())
            mask = self._green_mask_for_context(ctx, scores.device)
            scores[b][mask] += self.delta
        return scores
