"""The disparity surrogate FAIR-GEM, Fair-DER++ and Bias in Bios tune.py share, one copy for both suites."""

from __future__ import annotations

import torch


DISPARITY_MODES = {"unconditional", "conditional"}


def validate_disparity_mode(mode: str) -> str:
    if mode not in DISPARITY_MODES:
        expected = ", ".join(sorted(DISPARITY_MODES))
        raise ValueError(f"disparity_mode must be one of: {expected}")
    return mode


def conditional_disparity(losses: torch.Tensor, labels: torch.Tensor,
                          groups: torch.Tensor) -> tuple[torch.Tensor | None, int]:
    """(mean over labels of max_g - min_g cell loss, labels used); (None, 0) when no label has two cells.
    losses, labels, groups: [B]."""
    gaps = []
    unique_groups = groups.unique()
    for label in labels.unique():
        label_mask = labels == label
        cells = [
            losses[label_mask & (groups == group)].mean()
            for group in unique_groups
            if int((label_mask & (groups == group)).sum()) >= 2
        ]
        if len(cells) >= 2:
            stacked = torch.stack(cells)
            gaps.append(stacked.max() - stacked.min())
    if not gaps:
        return None, 0
    return torch.stack(gaps).mean(), len(gaps)
