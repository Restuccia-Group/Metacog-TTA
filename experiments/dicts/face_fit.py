"""FACE dictionary fitting (KL-regularised NMF, Bhusal et al. 2025).

:class:`FaceKLNMF` subclasses FACE's ``KL_NMF`` (``third_party/FACE/FACE/nmfkl.py``)
with three changes:

1. ``nndsvd_initialization`` uses a thin SVD (``full_matrices=False``), so memory
   is ``O(N*min(N,D))`` instead of ``O(N^2)``.
2. The device comes from ``common.env.device()``.
3. The reconstruction loss reduction is a parameter. With ``reduction='mean'``
   (FACE's default) the KL term is divided by ``N`` and the MSE by ``N*D``, so the
   effective KL weight is ``lam * D``; both are recorded.

The fit runs on cached activations, the same ``Z`` the monitors see. The KL term
uses the 1000-way ``fc`` head.
"""

from __future__ import annotations

import time
from typing import Callable

import torch
import torch.nn.functional as F

from ..common import env
from ..common.paths import add_face_to_syspath
from ..common.seeding import seed_all
from .artifact import DictArtifact

add_face_to_syspath()
from nmfkl import KL_NMF  # noqa: E402  (FACE is imported flat)


class FaceKLNMF(KL_NMF):
    """``KL_NMF`` with a thin-SVD init, configurable device and explicit loss reductions."""

    def __init__(self, model, device=None, rank: int = 25, **kw):
        super().__init__(
            model=model,
            imagenet_class=kw.pop("imagenet_class", 497),
            images_np=kw.pop("images_np", None),
            rank=rank,
            patch_size=kw.pop("patch_size", 224),
            batch_size=kw.pop("batch_size", 64),
            epsilon=kw.pop("epsilon", 1e-6),
            steps=kw.pop("steps", 22000),
            lambda_val=kw.pop("lambda_val", 1.0),
            learning_rate=kw.pop("learning_rate", 5e-4),
            device=device or str(env.device()),
        )

    def nndsvd_initialization(self, A, r):
        """NNDSVD init as in ``KL_NMF.nndsvd_initialization``, with a thin SVD."""
        U_svd, S_svd, V_svd = torch.linalg.svd(A, full_matrices=False)
        k = min(r, S_svd.numel())
        U = torch.zeros(A.shape[0], r, dtype=torch.float32, device=A.device)
        W = torch.zeros(r, A.shape[1], dtype=torch.float32, device=A.device)
        U[:, 0] = torch.sqrt(S_svd[0]) * torch.abs(U_svd[:, 0])
        W[0, :] = torch.sqrt(S_svd[0]) * torch.abs(V_svd[0, :])
        for i in range(1, k):
            u, v = U_svd[:, i], V_svd[i, :]
            u_pos, u_neg = torch.clamp(u, min=0), torch.clamp(-u, min=0)
            v_pos, v_neg = torch.clamp(v, min=0), torch.clamp(-v, min=0)
            u_norm, v_norm = torch.norm(u_pos), torch.norm(v_pos)
            if u_norm * v_norm > torch.norm(u_neg) * torch.norm(v_neg):
                U[:, i] = torch.sqrt(S_svd[i]) * u_pos / u_norm.clamp_min(1e-12)
                W[i, :] = torch.sqrt(S_svd[i]) * v_pos / v_norm.clamp_min(1e-12)
            else:
                U[:, i] = torch.sqrt(S_svd[i]) * u_neg / torch.norm(u_neg).clamp_min(1e-12)
                W[i, :] = torch.sqrt(S_svd[i]) * v_neg / torch.norm(v_neg).clamp_min(1e-12)
        if k < r:  # rank-deficient A: pad with a small positive constant
            U[:, k:] = 1e-4
            W[k:, :] = 1e-4
        return U, W

    def fit_from_activations(
        self,
        A: torch.Tensor,
        h_2d: Callable[[torch.Tensor], torch.Tensor] | None,
        lam: float,
        steps: int,
        lr: float,
        recon_reduction: str = "mean",
        epsilon: float = 1e-9,
        log_every: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Projected-Adam KL-NMF on pre-computed activations.

        Follows ``KL_NMF.nmf_kl_pgd`` without the image/patch front end, with the
        reconstruction reduction set by ``recon_reduction``.
        """
        dev = env.device()
        A = A.to(dev).float()
        N, D = A.shape
        U, W = self.nndsvd_initialization(A, self.rank)
        U = U.to(dev).requires_grad_(True)
        W = W.to(dev).requires_grad_(True)
        opt = torch.optim.Adam([U, W], lr=lr)

        target = None
        if lam > 0.0:
            if h_2d is None:
                raise ValueError("lam > 0 requires a head (h_2d)")
            with torch.no_grad():
                target = torch.softmax(h_2d(A), dim=-1)

        hist = {"mse": [], "kl": [], "total": []}
        prev = float("inf")
        t0 = time.time()
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            rec = U @ W
            if recon_reduction == "mean":  # FACE default: sum / (N*D)
                mse = F.mse_loss(rec, A)
            elif recon_reduction == "batchmean":  # sum / N, comparable to kl_div
                mse = (rec - A).pow(2).sum() / N
            else:
                raise ValueError(recon_reduction)

            if target is not None:
                kl = F.kl_div(torch.log_softmax(h_2d(rec), dim=-1), target, reduction="batchmean")
                total = mse + lam * kl
            else:
                kl = torch.zeros((), device=dev)
                total = mse

            total.backward()
            opt.step()
            with torch.no_grad():
                U.clamp_(min=0)
                W.clamp_(min=0)

            hist["mse"].append(mse.item())
            hist["kl"].append(kl.item())
            hist["total"].append(total.item())
            if log_every and (step + 1) % log_every == 0:
                print(f"    step {step + 1:6d}  mse {mse.item():.6f}  kl {kl.item():.6f}")
            if abs(prev - total.item()) < epsilon:
                break
            prev = total.item()

        hist["steps_run"] = len(hist["total"])
        hist["seconds"] = time.time() - t0
        hist["recon_reduction"] = recon_reduction
        hist["lam_nominal"] = lam
        # With reduction='mean' the KL weight relative to per-element MSE is lam*D.
        hist["lam_effective"] = lam * (D if recon_reduction == "mean" else 1)
        return U.detach(), W.detach(), hist


def fit_face(
    A: torch.Tensor,
    model,
    h_2d: Callable[[torch.Tensor], torch.Tensor] | None,
    rank: int = 25,
    lam: float = 1.0,
    steps: int = 22000,
    lr: float = 5e-4,
    seed: int = 0,
    tap: str = "layer4",
    recon_reduction: str = "mean",
    log_every: int = 0,
) -> DictArtifact:
    """Fit one FACE dictionary and wrap it in a :class:`DictArtifact`."""
    seed_all(seed)
    fitter = FaceKLNMF(model, rank=rank, lambda_val=lam, learning_rate=lr, steps=steps)
    U, W, hist = fitter.fit_from_activations(
        A, h_2d, lam=lam, steps=steps, lr=lr, recon_reduction=recon_reduction, log_every=log_every
    )
    # Tagged "face" at every lam, including 0 (FACE's optimizer without the KL term).
    # "nmf" is reserved for the sklearn solver.
    art = DictArtifact(
        W=W.cpu(),
        kind="face",
        rank=rank,
        lam=lam,
        seed=seed,
        tap=tap,
        meta={
            "fitter": "FaceKLNMF.fit_from_activations",
            "n_fit": int(A.shape[0]),
            "final_mse": hist["mse"][-1],
            "final_kl": hist["kl"][-1],
            "steps_run": hist["steps_run"],
            "seconds": hist["seconds"],
            "lam_effective": hist["lam_effective"],
            "recon_reduction": recon_reduction,
            "lr": lr,
        },
    )
    art.meta["u_fit_mean_l1"] = float(U.abs().sum(1).mean().item())
    return art


