# Two PRF schemes here. LeftHash for h=1 (the original paper).
# Anchored-minhash SelfHash for h>=2 (KGW v2, see alternative_prf_schemes.py in
# jwkirchenbauer/lm-watermarking).

import torch

# Fib47 as used in KGW v2 reference (alternative_prf_schemes.py).
_HASHINT_SEED = 2971215073
_HASHINT_TABLE_SIZE = 1_000_000

_HASHINT_TABLE: torch.Tensor | None = None


def _build_hashint_table() -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(_HASHINT_SEED)
    return torch.randperm(_HASHINT_TABLE_SIZE, generator=g)


def _get_table() -> torch.Tensor:
    global _HASHINT_TABLE
    if _HASHINT_TABLE is None:
        _HASHINT_TABLE = _build_hashint_table()
    return _HASHINT_TABLE


def hashint(x: int) -> int:
    """Mixer: token id (or any int) → uniformly-distributed int via lookup."""
    table = _get_table()
    return int(table[x % _HASHINT_TABLE_SIZE].item())


# Salt mod for downstream RNG seeding (must fit in int64).
_SEED_MOD = 2**63 - 1


def anchored_minhash_prf(
    context: tuple[int, ...] | list[int],
    candidate: int | None,
    salt_key: int,
) -> int:
    """The KGW v2 anchored-min PRF.

    If `candidate` is None: LeftHash variant; the seed is min over context only,
    salt_key * hashint(context[i]).

    If `candidate` is given: SelfHash variant; multiplies in hashint(candidate)
    before taking the min. The seed depends on (context, candidate) — the green
    decision is per-(context, candidate) pair, harder to steal.

    Returns a non-negative int suitable for `torch.Generator.manual_seed`.
    """
    if not context:
        # h=0 edge case — single global hash
        if candidate is None:
            return salt_key % _SEED_MOD
        return (salt_key * hashint(candidate)) % _SEED_MOD

    if candidate is None:
        seeds = [salt_key * hashint(c) for c in context]
    else:
        cand_h = hashint(candidate)
        seeds = [salt_key * hashint(c) * cand_h for c in context]
    return min(seeds) % _SEED_MOD


def additive_prf(
    context: tuple[int, ...] | list[int],
    candidate: int | None,
    salt_key: int,
) -> int:
    """Additive-polynomial PRF, h=1 default in our original KGW implementation.

    Provided for backwards compatibility with our pre-Phase-2 results.
    seed = salt_key * sum(context) [ + salt_key * candidate if selfhash ].
    """
    s = sum(context) if context else 0
    if candidate is not None:
        s += candidate
    return (salt_key * s) % _SEED_MOD
