"""Forgery & scrub LogitsProcessors / scrubbers built on a stolen greenlist."""
from __future__ import annotations

import torch
from transformers import LogitsProcessor


class StolenGreenLogitsProcessor(LogitsProcessor):
    """Bias logits using a STOLEN greenlist (not the true one).

    Use case: forgery — generate text that mimics a watermarked distribution
    without knowing the secret key. If the stolen list is accurate enough,
    the resulting text triggers the true detector (z > 4)."""

    def __init__(self, stolen: dict[int, set[int]], delta: float = 2.0, vocab_size: int = 0):
        self.stolen = stolen
        self.delta = delta
        self.V = vocab_size
        self._mask_cache: dict[int, torch.Tensor] = {}

    def _mask_for(self, prev: int, device) -> torch.Tensor | None:
        cached = self._mask_cache.get(prev)
        if cached is not None and cached.device == device:
            return cached
        green = self.stolen.get(prev)
        if not green:
            return None
        mask = torch.zeros(self.V, dtype=torch.bool, device=device)
        idx = torch.tensor(list(green), dtype=torch.long, device=device)
        mask[idx] = True
        self._mask_cache[prev] = mask
        return mask

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == 0:
            return scores
        for b in range(input_ids.shape[0]):
            prev = int(input_ids[b, -1].item())
            mask = self._mask_for(prev, scores.device)
            if mask is None:
                continue
            scores[b][mask] += self.delta
        return scores


def scrub_text(
    token_ids: list[int],
    prefix_length: int,
    stolen: dict[int, set[int]],
    clean_logits: torch.Tensor,  # shape [seq_len, V] — clean LM logits at each position
) -> tuple[list[int], int]:
    """Replace 'likely green' tokens in the suffix with the highest-prob
    non-stolen-green alternative according to a clean LM.

    Args:
        token_ids: full sequence (prompt + completion).
        prefix_length: length of the prompt prefix; only suffix is scrubbed.
        stolen: dict prev_token → set of stolen-green token ids.
        clean_logits: [len(token_ids) - 1, V] — clean LM next-token logits.
            Position i predicts token at position i+1.

    Returns:
        (scrubbed_ids, n_swapped)
    """
    out = list(token_ids)
    n_swapped = 0
    V = clean_logits.shape[-1]
    for i in range(max(prefix_length, 1), len(token_ids)):
        prev = int(token_ids[i - 1])
        curr = int(token_ids[i])
        green = stolen.get(prev)
        if not green or curr not in green:
            continue
        # Replace with argmax over non-green positions
        logits = clean_logits[i - 1].clone()
        for g in green:
            if 0 <= g < V:
                logits[g] = -float("inf")
        new_tok = int(torch.argmax(logits).item())
        if new_tok != curr:
            out[i] = new_tok
            n_swapped += 1
    return out, n_swapped
