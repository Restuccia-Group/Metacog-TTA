"""Rank-based AUROC.

AUROC is the Mann-Whitney U statistic computed from ranks, with ties counted as
0.5. ``pos`` is the OOD side and monitors are oriented higher = more OOD, so
AUROC > 0.5 means the monitor ranks in the expected direction.
"""

from __future__ import annotations

import numpy as np
import torch


def _as_np(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float64)


def auroc(pos, neg) -> float:
    """Rank-based AUROC (= P(score_pos > score_neg), ties counted as 0.5)."""
    p, n = _as_np(pos), _as_np(neg)
    if p.size == 0 or n.size == 0:
        return float("nan")
    allv = np.concatenate([p, n])
    ranks = _rankdata(allv)
    r_pos = ranks[: p.size].sum()
    return float((r_pos - p.size * (p.size + 1) / 2.0) / (p.size * n.size))


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


