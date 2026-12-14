"""Logit-based monitors (entropy, MSP, energy, logit norms) and ViM.

All scores are oriented higher = more OOD; signs are flipped here so every
monitor's AUROC is computed the same way.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def entropy(logits: torch.Tensor) -> torch.Tensor:
    """Predictive entropy ``H(p)``.  Higher = less confident."""
    logp = F.log_softmax(logits, dim=-1)
    return -(logp.exp() * logp).sum(-1)


def msp(logits: torch.Tensor) -> torch.Tensor:
    """Negated maximum softmax probability (SoTTA's cue), so higher = more OOD."""
    return -F.softmax(logits, dim=-1).max(-1).values


def energy(logits: torch.Tensor) -> torch.Tensor:
    """Free energy ``-logsumexp(logits)``; higher = more OOD."""
    return -torch.logsumexp(logits, dim=-1)


def logit_norm(logits: torch.Tensor) -> torch.Tensor:
    return -logits.norm(dim=-1)


def max_logit(logits: torch.Tensor) -> torch.Tensor:
    return -logits.max(-1).values


# --------------------------------------------------------------------------- #
# ViM
# --------------------------------------------------------------------------- #
class ViM:
    """Virtual-logit Matching (Wang et al. 2022).

    Features are centered at ``u = -pinv(W_fc) b_fc``. The residual is the norm in
    the complement of the principal subspace of centered training features,
    scaled by ``alpha = mean(max logit) / mean(residual)``. The score is
    ``alpha * residual - logsumexp(logits)``.
    """

    def __init__(self, principal_dim: int = 256):
        self.principal_dim = principal_dim
        self.u: torch.Tensor | None = None
        self.NS: torch.Tensor | None = None  # [d, d - principal_dim]
        self.alpha: float | None = None

    def fit(self, Z_train: torch.Tensor, fc: torch.nn.Linear) -> "ViM":
        dev = Z_train.device
        Wfc = fc.weight.detach().to(dev).float()
        bfc = fc.bias.detach().to(dev).float() if fc.bias is not None else torch.zeros(Wfc.shape[0], device=dev)
        self.u = -(torch.linalg.pinv(Wfc) @ bfc)

        Zc = Z_train.float() - self.u
        _, _, Vh = torch.linalg.svd(Zc, full_matrices=False)
        # Vh has min(N, d) rows, so cap p to keep the null-space basis nonempty.
        p = min(self.principal_dim, Vh.shape[0] - 1)
        if p < 1:
            raise ValueError(f"need at least 2 fit samples for ViM, got {Vh.shape[0]}")
        self.NS = Vh[p:].T.contiguous()  # null-space basis, [d, min(N,d)-p]
        self.meta = {"principal_dim_used": p, "null_dim": self.NS.shape[1]}

        resid = (Zc @ self.NS).norm(dim=1)
        logits = Z_train.float() @ Wfc.T + bfc
        self.alpha = float((logits.max(-1).values.mean() / resid.mean().clamp_min(1e-12)).item())
        return self

    def score(self, Z: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if self.NS is None or self.u is None or self.alpha is None:
            raise RuntimeError("ViM.fit must be called on clean training features first")
        resid = ((Z.float() - self.u) @ self.NS).norm(dim=1)
        vlogit = self.alpha * resid
        # ViM's OOD score is the virtual logit's share of the softmax; higher = more OOD
        return vlogit - torch.logsumexp(logits.float(), dim=-1)


LOGIT_MONITORS = {
    "entropy": entropy,
    "msp": msp,
    "energy": energy,
    "logit_norm": logit_norm,
    "max_logit": max_logit,
}
