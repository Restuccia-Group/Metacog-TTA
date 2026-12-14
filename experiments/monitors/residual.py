"""Concept-residual monitors. All scores are oriented higher = more OOD.

The main cue is ``m(z) = ||z - u V_s|| / ||z||`` with ``u`` the code of ``z``
against the frozen dictionary ``V_s``. The residual norm, the negated feature norm,
the reconstruction angle and the negative mass of the least-squares code are
returned as separate monitors.
"""

from __future__ import annotations

import torch

from ..common import env
from ..dicts import coders
from ..dicts.artifact import DictArtifact


def residual_scores(
    Z: torch.Tensor,
    art: DictArtifact,
    coder: str = "nnls",
    with_negmass: bool = True,
) -> dict[str, torch.Tensor]:
    """All residual-family scores for one (dictionary, coder) pair.

    Returns per-sample tensors on CPU, keyed by short monitor names.
    """
    dev = env.device()
    Z = Z.to(dev).float()
    W = art.W.to(dev).float()

    # dispatches to the SAE's amortized encoder when the artifact has one
    U, rec = coders.reconstruct_artifact(Z, art, coder)
    R = Z - rec
    r_norm_v = R.norm(dim=1)
    z_norm_v = Z.norm(dim=1)
    rec_norm = rec.norm(dim=1)
    cos_v = (Z * rec).sum(1) / (z_norm_v * rec_norm).clamp_min(1e-12)
    r = {
        "r_norm": r_norm_v,
        "z_norm": z_norm_v,
        "ratio": r_norm_v / z_norm_v.clamp_min(1e-12),
        "cos_recon": cos_v,
        "angle": torch.arccos(cos_v.clamp(-1.0, 1.0)),
    }

    out = {
        "ratio": r["ratio"],
        "r_norm": r["r_norm"],
        "z_norm": -r["z_norm"],  # negated: small ||Z|| indicates OOD
        "angle": r["angle"],
        "neg_cos": -r["cos_recon"],
    }
    # negmass applies to undercomplete dictionaries; SAEs are skipped.
    if with_negmass and getattr(art, "encoder", None) is None:
        U_ls = coders.code_pinv(Z, W)
        out.update({f"negmass_{k.split('_', 1)[1]}": v for k, v in coders.negmass(U_ls).items()})
    return {k: v.detach().cpu() for k, v in out.items()}
