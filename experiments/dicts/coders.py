"""Coefficient inference ``U`` against a frozen dictionary ``W`` (``Z ~ U W``).

``pinv`` is unconstrained least squares; its residual depends only on ``span(W)``.
``nnls`` codes onto the cone ``{u W : u >= 0}``, which matches post-ReLU features
``Z >= 0``. ``nnls`` is the deployed coder, and ``tau`` is calibrated with it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from ..common import env

CoderName = Literal["pinv", "nnls"]

#: FISTA convergence-check interval. Each check is a device sync, so it runs periodically.
CHECK_EVERY = 25


def code_pinv(Z: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Least-squares coefficients: ``U = Z W^T (W W^T)^+``.  May be negative."""
    W = W.to(Z.dtype)
    gram = W @ W.T
    return Z @ W.T @ torch.linalg.pinv(gram)


@dataclass(frozen=True)
class NNLSFactors:
    """FISTA quantities that depend only on ``W``: gram, its pseudo-inverse, step size.

    ``W`` is fixed during adaptation, so these are computed once.
    """

    W: torch.Tensor
    gram: torch.Tensor
    pinv_gram: torch.Tensor
    step: float

    @staticmethod
    def build(W: torch.Tensor) -> "NNLSFactors":
        gram = W @ W.T
        lip = torch.linalg.matrix_norm(gram, ord=2).clamp_min(1e-12)
        return NNLSFactors(W, gram, torch.linalg.pinv(gram), float(1.0 / lip))


def code_nnls_fast(Z: torch.Tensor, fac: NNLSFactors, iters: int = 100) -> torch.Tensor:
    """FISTA NNLS with precomputed factors and a fixed iteration count.

    With ``iters=100`` the result matches ``scipy.optimize.nnls`` to 1e-3 on a fitted
    dictionary and real layer4 GAP features (checked in :func:`demo`).
    """
    W = fac.W.to(Z.dtype)
    gram, step = fac.gram.to(Z.dtype), fac.step
    ZWt = Z @ W.T
    U = (Z @ W.T @ fac.pinv_gram.to(Z.dtype)).clamp_min(0.0)
    Y, t = U.clone(), 1.0
    for _ in range(iters):
        U_new = (Y - step * (Y @ gram - ZWt)).clamp_min(0.0)
        t_new = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        Y = U_new + ((t - 1.0) / t_new) * (U_new - U)
        U, t = U_new, t_new
    return U


def code_nnls(
    Z: torch.Tensor,
    W: torch.Tensor,
    iters: int = 300,
    tol: float = 1e-7,
) -> torch.Tensor:
    """Nonnegative least squares by FISTA with projection onto ``U >= 0``.

    Solves ``min_{U >= 0} 0.5 ||U W - Z||_F^2`` for all rows jointly, starting from
    the clamped pinv solution and stopping when the relative change falls below ``tol``.
    """
    W = W.to(Z.dtype)
    gram = W @ W.T  # [k,k]
    ZWt = Z @ W.T  # [N,k]
    lipschitz = torch.linalg.matrix_norm(gram, ord=2).clamp_min(1e-12)
    step = 1.0 / lipschitz

    U = code_pinv(Z, W).clamp_min(0.0)
    Y = U.clone()
    t = 1.0
    for i in range(iters):
        grad = Y @ gram - ZWt
        U_new = (Y - step * grad).clamp_min(0.0)
        t_new = 0.5 * (1.0 + (1.0 + 4.0 * t * t) ** 0.5)
        Y = U_new + ((t - 1.0) / t_new) * (U_new - U)
        # Checked every CHECK_EVERY steps: the comparison forces a device sync.
        converged = False
        if (i + 1) % CHECK_EVERY == 0:
            converged = bool((U_new - U).norm() / U.norm().clamp_min(1e-12) < tol)
        U, t = U_new, t_new
        if converged:
            break
    return U


def code_optimized(
    Z: torch.Tensor,
    W: torch.Tensor,
    h_2d=None,
    lam: float = 0.0,
    steps: int = 500,
    lr: float = 5e-4,
) -> torch.Tensor:
    """Fit-time-equivalent coder: ``U`` as a free Adam variable, clamped >= 0.

    Mirrors ``KL_NMF.nmf_kl_pgd`` with ``W`` held fixed. Diagnostic for the gap
    between fit-time codes and :func:`code_nnls`.
    """
    U = code_nnls(Z, W).clone().requires_grad_(True)
    opt = torch.optim.Adam([U], lr=lr)
    target = None
    if lam > 0.0 and h_2d is not None:
        with torch.no_grad():
            target = torch.softmax(h_2d(Z), dim=-1)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        rec = U @ W
        loss = torch.nn.functional.mse_loss(rec, Z)
        if target is not None:
            loss = loss + lam * torch.nn.functional.kl_div(
                torch.log_softmax(h_2d(rec), dim=-1), target, reduction="batchmean"
            )
        loss.backward()
        opt.step()
        with torch.no_grad():
            U.clamp_(min=0)
    return U.detach()


def code(Z: torch.Tensor, W: torch.Tensor, coder: CoderName = "nnls", **kw) -> torch.Tensor:
    if coder == "pinv":
        return code_pinv(Z, W)
    if coder == "nnls":
        return code_nnls(Z, W, **kw)
    raise ValueError(f"unknown coder {coder!r}")


def code_artifact(Z: torch.Tensor, art, coder: str = "nnls", **kw) -> torch.Tensor:
    """Code ``Z`` against a dictionary artifact, dispatching on its type.

    An artifact with an ``encoder`` (SAE) is coded by that encoder; others use
    ``coder``.
    """
    if getattr(art, "encoder", None) is not None:
        from .sae_fit import encode_with_artifact

        return encode_with_artifact(Z, art)
    return code(Z, art.W.to(Z.device).to(Z.dtype), coder, **kw)


def reconstruct_artifact(Z: torch.Tensor, art, coder: str = "nnls", **kw) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(U, reconstruction)``, honouring an SAE's decoder pre-bias."""
    U = code_artifact(Z, art, coder, **kw)
    W = art.W.to(Z.device).float()
    rec = U @ W
    enc = getattr(art, "encoder", None)
    if enc is not None:
        # The SAE works on scaled inputs; map the reconstruction back to Z's units.
        rec = (rec + enc["b_dec"].to(Z.device).float()) / float(enc.get("x_scale", 1.0))
    return U, rec


def residual(Z: torch.Tensor, U: torch.Tensor, W: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-sample residual quantities.

    ``ratio`` is ``||R|| / ||Z||`` with ``R = Z - U W``. ``r_norm`` and ``z_norm``
    are also returned as separate monitors, since feature norm alone is an OOD score.
    """
    rec = U @ W
    R = Z - rec
    r_norm = R.norm(dim=1)
    z_norm = Z.norm(dim=1)
    rec_norm = rec.norm(dim=1)
    cos = (Z * rec).sum(1) / (z_norm * rec_norm).clamp_min(1e-12)
    return {
        "r_norm": r_norm,
        "z_norm": z_norm,
        "ratio": r_norm / z_norm.clamp_min(1e-12),
        "cos_recon": cos,
        "angle": torch.arccos(cos.clamp(-1.0, 1.0)),
        "u_l1": U.abs().sum(1),
    }


def negmass(U_ls: torch.Tensor) -> dict[str, torch.Tensor]:
    """Negative-mass statistics of the *unconstrained* coefficients.

    ``negmass_frac = ||min(u,0)||_1 / ||u||_1``: how far the least-squares code
    leaves the nonnegative cone.
    """
    neg = U_ls.clamp(max=0.0).abs()
    l1 = U_ls.abs().sum(1).clamp_min(1e-12)
    return {
        "negmass_frac": neg.sum(1) / l1,
        "negmass_l1": neg.sum(1),
        "negmass_count": (U_ls < 0).sum(1).float(),
    }


def explained_variance(Z: torch.Tensor, W: torch.Tensor, coder: CoderName = "nnls") -> float:
    """Uncentered energy fraction captured by ``W`` under ``coder``.

    ``1 - ||Z - U W||_F^2 / ||Z||_F^2``. Used to compare dictionary families at
    matched explained variance.
    """
    Z = Z.to(env.device())
    W = W.to(env.device())
    U = code(Z, W, coder)
    num = (Z - U @ W).pow(2).sum()
    den = Z.pow(2).sum().clamp_min(1e-12)
    return float(1.0 - (num / den).item())


def demo() -> None:
    """Check the fast path against scipy's exact NNLS."""
    import time

    import numpy as np
    from scipy.optimize import nnls as scipy_nnls

    dev = env.device()

    def errors(W, Z, iters):
        U_exact = torch.tensor(
            np.stack([scipy_nnls(W.T.cpu().numpy(), z)[0] for z in Z.cpu().numpy()]),
            dtype=torch.float32, device=dev,
        )
        fac = NNLSFactors.build(W)
        U = code_nnls_fast(Z, fac, iters=iters)
        U_ref = code_nnls(Z, W, iters=4000, tol=0.0)
        act = lambda u: (u > 1e-6).sum(1)  # noqa: E731
        return {
            "d_scipy": (U - U_exact).abs().max().item(),
            "d_ref": (U - U_ref).abs().max().item(),
            "act_vs_ref": torch.equal(act(U), act(U_ref)),
            "act_vs_scipy": (act(U) == act(U_exact)).float().mean().item(),
            "cond": torch.linalg.cond(W @ W.T).item(),
            "fac": fac,
        }

    # The deployed configuration: a fitted dictionary, real post-ReLU GAP features.
    from ..cache.activations import load_arm
    from ..common.paths import dicts_root
    from ..data.streams import ArmSpec
    from .artifact import DictArtifact

    # Use whichever fitted FACE lam=1 dictionary is on disk.
    cands = sorted(dicts_root().glob("face-lam1-k*-s0-layer4-*.pt"))
    if not cands:
        raise SystemExit(f"no fitted FACE dictionary in {dicts_root()}; run 03_fit_dicts")
    print(f"  dictionary                    {cands[-1].name}")
    W_fit = DictArtifact.load(cands[-1]).W.to(dev).float()
    Z_real = load_arm(ArmSpec("id", None, None, "test"))["z"][:64].to(dev).float()
    real = errors(W_fit, Z_real, 100)
    print(f"  fitted dict + real features   cond(gram) = {real['cond']:.3g}")
    print(f"    max|dU| vs scipy nnls       {real['d_scipy']:.2e}   (tolerance 1e-3)")
    print(f"    u_active agreement vs scipy {real['act_vs_scipy']:.4f}")
    assert real["d_scipy"] < 1e-3, f"deployed config exceeds tolerance: {real['d_scipy']:.2e}"
    assert real["act_vs_ref"], "u_active differs from the 4000-iteration reference"

    # Informational: a dense random dictionary is far worse conditioned.
    g = torch.Generator(device="cpu").manual_seed(0)
    synth = errors(torch.rand(25, 512, generator=g).to(dev),
                   torch.rand(64, 512, generator=g).to(dev) * 3.0, 100)
    print(f"  dense random dict (control)   cond(gram) = {synth['cond']:.3g}")
    print(f"    max|dU| vs scipy nnls       {synth['d_scipy']:.2e}   (not asserted)")

    def timed(fn):
        fn()
        if env.is_cuda():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            fn()
        if env.is_cuda():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / 5 * 1e3

    t_slow = timed(lambda: code_nnls(Z_real, W_fit))
    t_fast = timed(lambda: code_nnls_fast(Z_real, real["fac"]))
    print(f"  code_nnls      {t_slow:8.2f} ms/batch")
    print(f"  code_nnls_fast {t_fast:8.2f} ms/batch   {t_slow / t_fast:5.1f}x")
    print("coders: ok")


if __name__ == "__main__":
    demo()
