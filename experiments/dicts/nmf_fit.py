"""Output-agnostic dictionaries: sklearn NMF and a random nonnegative null.

:func:`fit_nmf` is the CRAFT stand-in (Fel et al. 2023): plain NMF on the same
activations, with no term involving the model output. :func:`fit_random` draws
random nonnegative atoms at matched ``k``.
"""

from __future__ import annotations

import numpy as np
import torch

from ..common.seeding import seed_all
from .artifact import DictArtifact


def fit_nmf(
    A: torch.Tensor,
    rank: int = 25,
    seed: int = 0,
    tap: str = "layer4",
    max_iter: int = 1000,
    kind: str = "nmf",
) -> DictArtifact:
    from sklearn.decomposition import NMF

    seed_all(seed)
    X = A.cpu().numpy().astype(np.float64)
    X = np.clip(X, 0.0, None)  # inputs are post-ReLU; clip guards against fp noise
    model = NMF(n_components=rank, init="nndsvd", random_state=seed, max_iter=max_iter, tol=1e-6)
    U = model.fit_transform(X)
    W = model.components_
    return DictArtifact(
        W=torch.from_numpy(W).float(),
        kind=kind,  # type: ignore[arg-type]
        rank=rank,
        lam=0.0,
        seed=seed,
        tap=tap,
        meta={
            "fitter": "sklearn.decomposition.NMF",
            "n_fit": int(A.shape[0]),
            "n_iter": int(model.n_iter_),
            "reconstruction_err": float(model.reconstruction_err_),
            "u_fit_mean_l1": float(np.abs(U).sum(1).mean()),
        },
    )


def fit_random(dim: int, rank: int = 25, seed: int = 0, tap: str = "layer4", scale: float = 1.0) -> DictArtifact:
    """Random nonnegative dictionary with unit-norm atoms (dimensionality null)."""
    seed_all(seed)
    g = torch.Generator().manual_seed(seed)
    W = torch.rand(rank, dim, generator=g) * scale
    W = W / W.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return DictArtifact(W=W, kind="random", rank=rank, lam=None, seed=seed, tap=tap, meta={"fitter": "uniform[0,1)"})
