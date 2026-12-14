"""PCA dictionaries, matched to NMF/FACE either by rank ``k`` or by explained variance.

Subspaces are uncentered by default (top right-singular vectors of ``Z``), so they
pass through the origin like the NMF cone. ViM, which centers, is in
``monitors/baselines.py``.
"""

from __future__ import annotations

import torch

from ..common import env
from .artifact import DictArtifact


def fit_pca(A: torch.Tensor, rank: int = 25, seed: int = 0, tap: str = "layer4", center: bool = False) -> DictArtifact:
    dev = env.device()
    X = A.to(dev).float()
    mean = X.mean(0, keepdim=True) if center else torch.zeros(1, X.shape[1], device=dev)
    Xc = X - mean
    # thin SVD, since N >> D
    _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    W = Vh[:rank].contiguous()
    energy = (S**2)
    ev = float((energy[:rank].sum() / energy.sum().clamp_min(1e-12)).item())
    return DictArtifact(
        W=W.cpu(),
        kind="pca",
        rank=rank,
        lam=None,
        seed=seed,
        tap=tap,
        ev_clean=ev,
        meta={
            "fitter": "torch.linalg.svd",
            "centered": center,
            "mean": mean.cpu().tolist() if center else None,
            "singular_values_head": S[: min(64, S.numel())].cpu().tolist(),
            "ev_coder": "orthogonal projection",
        },
    )


def match_by_explained_variance(
    A: torch.Tensor,
    target_ev: float,
    max_rank: int | None = None,
    seed: int = 0,
    tap: str = "layer4",
    center: bool = False,
    coder: str = "nnls",
) -> DictArtifact:
    """Smallest PCA rank whose clean-source explained variance reaches ``target_ev``.

    Explained variance is measured under ``coder`` (the deployed NNLS coder by
    default), the same coder used for the NMF/FACE side. Binary search over rank,
    since explained variance is monotone in rank.
    """
    from . import coders as _coders

    dev = env.device()
    X = A.to(dev).float()
    cap = max_rank or min(X.shape)
    lo, hi = 1, cap
    best = cap
    while lo <= hi:
        mid = (lo + hi) // 2
        art_mid = fit_pca(A, rank=mid, seed=seed, tap=tap, center=center)
        ev = _coders.explained_variance(A, art_mid.W, coder=coder)
        if ev >= target_ev:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1

    art = fit_pca(A, rank=best, seed=seed, tap=tap, center=center)
    art.meta["ev_projection"] = art.ev_clean
    art.ev_clean = _coders.explained_variance(A, art.W, coder=coder)
    art.meta["ev_coder"] = coder
    art.meta["matched_to_ev"] = target_ev
    art.meta["matching"] = f"explained_variance ({coder})"
    return art
