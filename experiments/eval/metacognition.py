"""Signal-detection measures of monitoring quality: d', type-2 AUROC, meta-d', M-ratio.

These measure whether a monitor tracks the object level's correctness (Nelson &
Narens 1990; Maniscalco & Lau 2012), as opposed to the distribution discrimination
scored in ``monitor_bank``. ``d'`` is type-1 sensitivity, ``AUROC2`` is the
nonparametric type-2 sensitivity, ``meta-d'`` is type-2 sensitivity in type-1
units, and ``M-ratio = meta-d' / d'`` is metacognitive efficiency.

Monitors are oriented higher = more likely wrong, so ``AUROC2`` treats incorrect
predictions as positives and 0.5 is chance. OOD samples (``y < 0``) are excluded,
since correctness is undefined outside the label space.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .stats import auroc


def _z(p: float) -> float:
    """Inverse standard normal CDF, via the error function (no scipy needed)."""
    p = min(max(p, 1e-6), 1 - 1e-6)
    # ppf(p) = sqrt(2) * erfinv(2p - 1)
    return math.sqrt(2.0) * _erfinv(2.0 * p - 1.0)


def _erfinv(x: float) -> float:
    # Giles (2011) rational approximation; sufficient precision for d' reporting.
    w = -math.log((1.0 - x) * (1.0 + x))
    if w < 5.0:
        w -= 2.5
        p = 2.81022636e-08
        for c in (3.43273939e-07, -3.5233877e-06, -4.39150654e-06, 0.00021858087, -0.00125372503,
                  -0.00417768164, 0.246640727, 1.50140941):
            p = p * w + c
    else:
        w = math.sqrt(w) - 3.0
        p = -0.000200214257
        for c in (0.000100950558, 0.00134934322, -0.00367342844, 0.00573950773, -0.0076224613,
                  0.00943887047, 1.00167406, 2.83297682):
            p = p * w + c
    return p * x


def dprime_2afc_equivalent(p_correct: float) -> float:
    """``d'`` implied by proportion correct under an unbiased 2AFC model.

    For a C-way classifier this is a monotone rescaling of accuracy onto the ``d'``
    scale; report it with ``p_correct``.
    """
    return math.sqrt(2.0) * _z(p_correct)


def dprime_mafc_equivalent(p_correct: float, m: int, n_grid: int = 4001) -> float:
    """``d'`` implied by proportion correct in an unbiased ``m``-alternative task.

    Inverts ``Pc(d') = int phi(x - d') Phi(x)^(m-1) dx`` numerically by bisection.
    """
    if m < 2:
        raise ValueError("m must be >= 2")
    lo, hi = 0.0, 12.0
    target = min(max(p_correct, 1.0 / m + 1e-9), 1 - 1e-9)
    x = np.linspace(-9.0, 12.0, n_grid)
    Phi = 0.5 * (1.0 + np.vectorize(lambda v: math.erf(v / math.sqrt(2.0)))(x))

    def pc_of(d: float) -> float:
        """P(correct) for signal at ``d`` against ``m-1`` noise alternatives."""
        signal = np.exp(-0.5 * (x - d) ** 2) / math.sqrt(2 * math.pi)
        return float(np.trapezoid(signal * Phi ** (m - 1), x))

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if pc_of(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def type2_auroc(scores: torch.Tensor, correct: torch.Tensor) -> float:
    """``AUROC2``: monitor separating errors (positive) from correct responses.

    NaN when all predictions are correct or all are wrong.
    """
    s = scores.detach().cpu().float()
    c = correct.detach().cpu().bool()
    if c.all() or (~c).all():
        return float("nan")
    return auroc(s[~c], s[c])


def meta_dprime(
    scores: torch.Tensor,
    correct: torch.Tensor,
    n_bins: int = 4,
    m: int = 2,
) -> dict:
    """``meta-d'`` from ``AUROC2``, via the equal-variance Gaussian relation.

    ``meta-d' = sqrt(2) * z(AUROC2)``, the closed-form equal-variance SDT inverse of
    type-2 AUC. This approximates the Maniscalco & Lau maximum-likelihood estimator
    and assumes an unbiased object level. ``n_bins`` is recorded in the output only.

    Returns ``meta_dprime``, the ``d'`` it is compared against, and ``m_ratio``.
    """
    a2 = type2_auroc(scores, correct)
    pc = float(correct.detach().cpu().float().mean().item())
    d1 = dprime_mafc_equivalent(pc, m) if m > 2 else dprime_2afc_equivalent(pc)
    md = math.sqrt(2.0) * _z(a2) if np.isfinite(a2) else float("nan")
    return {
        "auroc2": a2,
        "p_correct": pc,
        "dprime": d1,
        "dprime_kind": f"{m}afc_equivalent",
        "meta_dprime": md,
        "m_ratio": (md / d1) if (np.isfinite(md) and d1 > 1e-9) else float("nan"),
        "n": int(correct.numel()),
        "n_bins": n_bins,
        "estimator": "closed-form equal-variance SDT (not Maniscalco-Lau MLE)",
    }


def correctness(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Object-level correctness mask, ID samples only (``y >= 0``)."""
    pred = logits.detach().cpu().argmax(-1)
    yy = y.detach().cpu()
    return (pred == yy)[yy >= 0]


