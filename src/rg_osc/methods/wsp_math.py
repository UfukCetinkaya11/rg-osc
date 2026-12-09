"""Pure math utilities for Token-Level Loop-Onset Contrast and WSP projection."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def detect_token_loop_spans(
    token_ids: Sequence[int],
    *,
    ngram_size: int = 12,
    min_repeats: int = 2,
    healthy_window: int = 128,
) -> tuple[list[int], list[int]]:
    """Split generated token indices into (healthy_positions, loop_positions).

    Scans for repeated token n-grams (trying ngram_size, then 6, then 4).
    Tokens belonging to 2nd+ occurrences of repeated spans are labeled looping;
    tokens strictly before the first loop onset (capped by healthy_window) are
    labeled early healthy reasoning tokens.
    """
    n_toks = len(token_ids)
    if n_toks == 0:
        return [], []

    loop_pos_set: set[int] = set()
    first_repeat_onset: int | None = None

    candidate_sizes: list[int] = []
    for sz in (ngram_size, 6, 4):
        if sz <= n_toks // 2 and sz not in candidate_sizes:
            candidate_sizes.append(sz)

    for sz in candidate_sizes:
        seen: dict[tuple[int, ...], list[int]] = {}
        for i in range(n_toks - sz + 1):
            gram = tuple(token_ids[i : i + sz])
            seen.setdefault(gram, []).append(i)
        for starts in seen.values():
            if len(starts) >= min_repeats:
                second_start = starts[1]
                if first_repeat_onset is None or second_start < first_repeat_onset:
                    first_repeat_onset = second_start
                for st in starts[1:]:
                    for pos in range(st, st + sz):
                        loop_pos_set.add(pos)
        if loop_pos_set:
            break

    if first_repeat_onset is None:
        return list(range(min(n_toks, healthy_window))), []

    healthy_end = min(first_repeat_onset, healthy_window)
    healthy_positions = list(range(healthy_end))
    loop_positions = sorted(loop_pos_set)
    return healthy_positions, loop_positions


def subsample_indices(indices: list[int], max_count: int) -> list[int]:
    """Evenly subsample a list of indices down to at most max_count entries."""
    if len(indices) <= max_count:
        return indices
    step = len(indices) / max_count
    return [indices[int(i * step)] for i in range(max_count)]


def compute_repetition_direction(
    looping_acts: torch.Tensor,
    clean_acts: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Extract top unit principal repetition direction u in R^d via float32 SVD."""
    if looping_acts.ndim != 2 or clean_acts.ndim != 2:
        raise ValueError("Expected 2D activation matrices [N, d_model].")
    mu_clean = clean_acts.float().mean(dim=0, keepdim=True)
    mu_loop = looping_acts.float().mean(dim=0, keepdim=True)
    centered = looping_acts.float() - mu_clean

    _, singular_values, vh = torch.linalg.svd(centered, full_matrices=False)
    u = vh[0]
    u = u / u.norm().clamp_min(1e-12)

    mean_diff = (mu_loop - mu_clean).squeeze(0)
    if float(torch.dot(u, mean_diff).item()) < 0.0:
        u = -u
    top_sv = float(singular_values[0].item()) if singular_values.numel() > 0 else 0.0
    return u, top_sv


def compute_wsp_down_proj_delta(
    weight: torch.Tensor,
    direction_u: torch.Tensor,
    *,
    top_k_cols: int = 64,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, list[int], float]:
    """Compute WSP projection ablation delta: W[:, cols] -= alpha * outer(u, u @ W[:, cols])."""
    w_f32 = weight.detach().cpu().float()
    u = direction_u.detach().cpu().float()
    u = u / u.norm().clamp_min(1e-12)
    if w_f32.ndim != 2 or w_f32.shape[0] != u.shape[0]:
        raise ValueError(
            f"Incompatible shapes: down_proj {tuple(w_f32.shape)} vs u {tuple(u.shape)}."
        )

    k = min(top_k_cols, w_f32.shape[1])
    projections = torch.matmul(u, w_f32)
    scores = projections.abs()
    topk_vals, topk_idx = torch.topk(scores, k=k, largest=True, sorted=True)

    delta = torch.zeros_like(w_f32)
    delta[:, topk_idx] = -alpha * torch.outer(u, projections[topk_idx])
    mean_align = float(topk_vals.mean().item())
    return delta, [int(i) for i in topk_idx.tolist()], mean_align
