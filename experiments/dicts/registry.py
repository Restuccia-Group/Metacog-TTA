"""Fit the dictionary family (FACE over lambda, sklearn NMF, PCA, random) and score fidelity.

Fidelity (reconstruction error, KL and decision agreement on clean ID) is
reported next to each detection AUROC.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn.functional as F

from ..common import env
from . import coders
from .artifact import DictArtifact
from .nmf_fit import fit_nmf, fit_random
from .pca_fit import fit_pca

#: FACE lambda sweep. The effective KL weight is lambda*D (see dicts/face_fit.py).
LAMBDAS: tuple[float, ...] = (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
RANKS: tuple[int, ...] = (25,)


def build_all(
    A_fit: torch.Tensor,
    model,
    h_2d_1000: Callable[[torch.Tensor], torch.Tensor],
    ranks: Sequence[int] = RANKS,
    lams: Sequence[float] = LAMBDAS,
    seeds: Sequence[int] = (0,),
    steps: int = 22000,
    lr: float = 5e-4,
    tap: str = "layer4",
    include_pca: bool = True,
    include_nulls: bool = True,
    label_space: str = "y10",
    nmf_max_iter: int = 4000,
    verbose: bool = True,
) -> list[DictArtifact]:
    """Fit every dictionary in the design and return the artifacts.

    ``A_fit`` holds clean-source activations from the ``fit`` split.
    """
    from .face_fit import fit_face  # local import: adds FACE to sys.path

    arts: list[DictArtifact] = []
    dim = A_fit.shape[1]

    for rank in ranks:
        for seed in seeds:
            for lam in lams:
                if verbose:
                    print(f"  fitting FACE  k={rank} lam={lam:g} seed={seed}")
                arts.append(
                    fit_face(
                        A_fit, model, h_2d_1000, rank=rank, lam=lam, steps=steps, lr=lr, seed=seed, tap=tap
                    )
                )
            if verbose:
                print(f"  fitting sklearn NMF  k={rank} seed={seed}  (CRAFT stand-in)")
            arts.append(fit_nmf(A_fit, rank=rank, seed=seed, tap=tap, max_iter=nmf_max_iter))
            if include_pca:
                arts.append(fit_pca(A_fit, rank=rank, seed=seed, tap=tap))
            if include_nulls:
                arts.append(fit_random(dim, rank=rank, seed=seed, tap=tap))

    for art in arts:
        art.label_space = label_space

    # Explained variance under the deployed NNLS coder for every family. PCA's
    # projection EV is kept in meta["ev_projection"].
    for art in arts:
        if art.kind == "pca":
            art.meta["ev_projection"] = art.ev_clean
        art.ev_clean = coders.explained_variance(A_fit, art.W, coder="nnls")
        art.meta["ev_coder"] = "nnls"

    return arts


@torch.no_grad()
def fidelity(
    art: DictArtifact,
    A_clean: torch.Tensor,
    h_2d: Callable[[torch.Tensor], torch.Tensor],
    y: torch.Tensor | None = None,
    coder: str = "nnls",
    label: str = "h1000",
) -> dict:
    """Reconstruction fidelity on clean ID under ``coder``.

    Returns MSE, KL between head outputs on ``Z`` and on the reconstruction,
    explained variance, argmax agreement, and accuracies when ``y`` is given.
    Stored in ``art.fidelity[label]``.
    """
    dev = env.device()
    Z = A_clean.to(dev).float()
    W = art.W.to(dev).float()
    U = coders.code(Z, W, coder)
    rec = U @ W

    logits_z = h_2d(Z)
    logits_rec = h_2d(rec)
    out = {
        "coder": coder,
        "mse": float(F.mse_loss(rec, Z).item()),
        "kl": float(
            F.kl_div(torch.log_softmax(logits_rec, -1), torch.softmax(logits_z, -1), reduction="batchmean").item()
        ),
        "ev": float((1.0 - (Z - rec).pow(2).sum() / Z.pow(2).sum().clamp_min(1e-12)).item()),
        "agreement": float((logits_rec.argmax(-1) == logits_z.argmax(-1)).float().mean().item()),
    }
    if y is not None:
        y = y.to(dev)
        keep = y >= 0
        out["acc_orig"] = float((logits_z.argmax(-1)[keep] == y[keep]).float().mean().item())
        out["acc_recon"] = float((logits_rec.argmax(-1)[keep] == y[keep]).float().mean().item())
    # keyed by head label, since KL and agreement depend on the head
    art.fidelity[label] = out
    return out


def save_all(arts: Sequence[DictArtifact]) -> list[Path]:
    return [a.save() for a in arts]


