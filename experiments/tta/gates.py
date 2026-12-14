"""Gates: which samples of a batch enter the Tent loss.

Every gate scores samples with higher = more likely rejected. Score-based gates take
either a fixed ``tau``, calibrated leave-one-corruption-out (LOCO) on clean ID plus the
corruptions not under test, or a quantile ``q`` that admits the same count in every arm.
The windowed gates (``adaptive``, ``owttt``, ``entropy_otsu``) set their threshold by
:func:`otsu_threshold` over a sliding window of recent scores (OWTTT Eq. 3).

``oracle`` admits exactly the ID samples, ``antioracle`` only the OOD ones, and
``random`` a random subset of matched size.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import torch

from ..dicts import coders
from ..dicts.artifact import DictArtifact
from ..monitors import baselines as B

GateKind = Literal["none", "entropy", "entropy_otsu", "uact", "dual", "soft_mass",
                   "soft_dual", "owttt", "adaptive", "oracle", "antioracle", "random"]


class Gate(Protocol):
    kind: str

    def score(self, z: torch.Tensor, logits: torch.Tensor, is_id: torch.Tensor) -> torch.Tensor:
        """Higher = more likely to be rejected."""

    def mask(self, scores: torch.Tensor, q: float | None = None, tau: float | None = None) -> torch.Tensor:
        """True = admit to the update."""


@dataclass
class _Base:
    kind: str = "none"
    seed: int = 0
    _gen: torch.Generator | None = field(default=None, repr=False)

    def mask(self, scores: torch.Tensor, q: float | None = None, tau: float | None = None) -> torch.Tensor:
        if q is not None and tau is not None:
            raise ValueError("specify q (quantile mode) or tau (fixed-threshold mode), not both")
        if q is None and tau is None:
            return torch.ones_like(scores, dtype=torch.bool)
        if q is not None:
            if q >= 1.0:
                return torch.ones_like(scores, dtype=torch.bool)
            n = scores.numel()
            k = max(1, int(round(q * n)))
            # admit the k lowest scores; ties broken by index, deterministically
            idx = torch.argsort(scores, stable=True)[:k]
            m = torch.zeros(n, dtype=torch.bool, device=scores.device)
            m[idx] = True
            return m
        return scores < tau


@dataclass
class NoGate(_Base):
    kind: str = "none"

    def score(self, z, logits, is_id):
        return torch.zeros(logits.shape[0], device=logits.device)

    def mask(self, scores, q=None, tau=None):
        return torch.ones_like(scores, dtype=torch.bool)


@dataclass
class EntropyGate(_Base):
    kind: str = "entropy"

    def score(self, z, logits, is_id):
        return B.entropy(logits)


@dataclass
class RatioGate(_Base):
    """Admit iff every channel is below its calibrated threshold.

    The score is the max of standardised exceedances::

        score = max((c - tau_u) / s_u, (H - tau_H) / s_H)
        admit = score < 0

    which equals ``c < tau_u and H < tau_H``. Subtraction keeps the inequality correct
    for negatively oriented channels (``tau_u < 0``). The positive scales ``s_u``,
    ``s_H`` make the channels commensurable for quantile-mode ranking, where the gate
    ranks each sample by its worse channel. ``tau_H = None`` gives the single-channel
    ``uact`` gate. The factors are built once from the frozen source dictionary.
    """

    kind: str = "uact"
    art: DictArtifact | None = None
    fac: coders.NNLSFactors | None = field(default=None, repr=False)
    tau_u: float = float("inf")
    tau_H: float | None = None
    scale_u: float = 1.0
    scale_H: float = 1.0
    eps: float = 1e-6  # absolute active-set threshold
    #: Summary of the NNLS code to gate on: ``ratio`` (||z - u V_s|| / ||z||),
    #: ``u_l2``, ``u_l1`` or ``u_active``. ``ratio`` has the highest Stage 1
    #: competence AUROC and is the default.
    channel: str = "ratio"

    def factors(self, device) -> coders.NNLSFactors:
        if self.fac is None:
            if self.art is None:
                raise ValueError("RatioGate needs a DictArtifact")
            object.__setattr__(self, "fac", coders.NNLSFactors.build(
                self.art.W.to(device).float()))
        return self.fac

    def competence(self, z: torch.Tensor) -> torch.Tensor:
        """The competence channel, oriented higher = more OOD."""
        with torch.no_grad():  # no gradient flows from the monitor into the adapting model
            U = coders.code_nnls_fast(z.detach().float(), self.factors(z.device)).clamp_min(0)
            if self.channel == "u_active":
                return (U > self.eps).sum(1).float()
            if self.channel == "u_l1":
                return -U.sum(1)  # weak total concept response is the OOD direction
            if self.channel == "u_l2":
                return -U.norm(dim=1)
            if self.channel == "ratio":
                # ||R|| / ||Z||, oriented high = OOD
                W = self.factors(z.device).W
                R = z.detach().float() - U @ W
                return R.norm(dim=1) / (z.detach().float().norm(dim=1) + 1e-12)
            raise ValueError(f"unknown channel {self.channel!r}")

    def score(self, z, logits, is_id):
        s = (self.competence(z) - self.tau_u) / max(self.scale_u, 1e-12)
        if self.tau_H is not None:
            s = torch.maximum(
                s, (B.entropy(logits.detach()) - self.tau_H) / max(self.scale_H, 1e-12))
        return s


@dataclass
class OracleGate(_Base):
    kind: str = "oracle"

    def score(self, z, logits, is_id):
        return (~is_id.to(logits.device).bool()).float()


@dataclass
class AntiOracleGate(_Base):
    kind: str = "antioracle"

    def score(self, z, logits, is_id):
        return is_id.to(logits.device).bool().float()


@dataclass
class RandomGate(_Base):
    kind: str = "random"

    def score(self, z, logits, is_id):
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        return torch.rand(logits.shape[0], generator=g).to(logits.device)


# --------------------------------------------------------------------------- #
# Soft gating
# --------------------------------------------------------------------------- #
def soft_weight(x: torch.Tensor, tau: float, scale: float, temp: float = 1.0) -> torch.Tensor:
    """Map a "higher = worse" score to an admission weight in [0, 1].

    ``w = sigmoid((tau - x) / (temp * scale))``, so ``w = 0.5`` exactly at the
    calibrated threshold and ``temp -> 0`` recovers the hard indicator ``x < tau``.
    """
    return torch.sigmoid((tau - x) / max(temp * abs(scale), 1e-12))


def match_mean_weight(x: torch.Tensor, tau: float, scale: float, temp: float,
                      target: float, iters: int = 40) -> torch.Tensor:
    """Soft weights with the threshold shifted so their mean equals ``target``.

    Puts soft and hard gates at equal admitted mass. The mean is monotone in the
    offset, so bisection converges.
    """
    lo, hi = -1e4, 1e4
    span = float(x.abs().max()) + abs(scale) + 1.0
    lo, hi = -span * 20, span * 20
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if float(soft_weight(x, tau + mid, scale, temp).mean()) < target:
            lo = mid
        else:
            hi = mid
    return soft_weight(x, tau + 0.5 * (lo + hi), scale, temp)


@dataclass
class SoftGate(_Base):
    """Product of per-channel admission weights in [0, 1].

    ``w = prod_k sigmoid((tau_k - x_k) / s_k)``. For binary weights the product is the
    logical AND, so this is the smooth extension of :class:`RatioGate`. Tent's loss is
    the weighted mean ``sum(w*H) / sum(w)``.
    """

    kind: str = "soft_dual"
    art: DictArtifact | None = None
    fac: coders.NNLSFactors | None = field(default=None, repr=False)
    tau_u: float = float("inf")
    tau_H: float | None = None
    scale_u: float = 1.0
    scale_H: float = 1.0
    temp: float = 1.0
    #: Same default as :class:`RatioGate`.
    channel: str = "ratio"
    eps: float = 1e-6
    #: if set, weights are shifted so their batch mean equals this admission rate
    match_rate: float | None = None

    def _ratio_gate(self) -> "RatioGate":
        return RatioGate(art=self.art, fac=self.fac, channel=self.channel, eps=self.eps)

    def weights(self, z: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        parts = []
        if self.tau_u != float("inf"):
            c = self._ratio_gate().competence(z)
            parts.append((c, self.tau_u, self.scale_u))
        if self.tau_H is not None:
            parts.append((B.entropy(logits.detach()), self.tau_H, self.scale_H))
        if not parts:
            return torch.ones(logits.shape[0], device=logits.device)
        if self.match_rate is not None:
            # Each of the k factors is matched to match_rate ** (1/k).
            per_target = self.match_rate ** (1.0 / len(parts))
            w = torch.ones_like(parts[0][0])
            for x, t, sc in parts:
                w = w * match_mean_weight(x, t, sc, self.temp, per_target)
            return w
        w = torch.ones_like(parts[0][0])
        for x, t, sc in parts:
            w = w * soft_weight(x, t, sc, self.temp)
        return w

    def score(self, z, logits, is_id):
        # Higher = more likely rejected, matching the hard gates' ordering.
        return 1.0 - self.weights(z, logits)

    def mask(self, scores, q=None, tau=None):
        return torch.ones_like(scores, dtype=torch.bool)


def otsu_threshold(s: torch.Tensor, grid: float = 0.01,
                   lo: float = 0.0, hi: float = 1.0) -> float:
    """Threshold minimising the sum of the two clusters' variances (OWTTT Eq. 3).

    Exhaustive search over ``[lo, hi]`` in steps of ``grid``. The sum is unweighted, as
    in OWTTT; classic Otsu weights each variance by cluster size. Returns ``inf``
    (admit all) for fewer than 8 scores.
    """
    if s.numel() < 8:
        return float("inf")                 # admit everything until the window fills
    best, best_tau = float("inf"), float("inf")
    for t in torch.arange(lo, hi + 1e-9, grid):
        a, b = s[s > t], s[s <= t]
        if a.numel() < 2 or b.numel() < 2:
            continue
        v = float(a.var(unbiased=False) + b.var(unbiased=False))
        if v < best:
            best, best_tau = v, float(t)
    return best_tau


@dataclass
class _WindowedOtsu(_Base):
    """Hard gate on a cue in [0, 1], thresholded by :func:`otsu_threshold`.

    Subclasses supply ``cue(z, logits)``. The threshold comes from the window as it
    stood before the current batch, so each batch is judged on earlier samples only.
    """

    window: int = 512
    grid: float = 0.01
    _buf: torch.Tensor | None = field(default=None, repr=False)

    def cue(self, z: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def last_tau(self) -> float:
        return otsu_threshold(self._buf, self.grid) if self._buf is not None \
            else float("inf")

    def weights(self, z: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        c = self.cue(z, logits)
        tau = self.last_tau()
        buf = c.detach().cpu() if self._buf is None else \
            torch.cat([self._buf, c.detach().cpu()])[-self.window:]
        object.__setattr__(self, "_buf", buf)
        return (c <= tau).to(logits.dtype)

    def score(self, z, logits, is_id):
        return 1.0 - self.weights(z, logits)

    def mask(self, scores, q=None, tau=None):
        return torch.ones_like(scores, dtype=torch.bool)


@dataclass
class AdaptiveGate(_WindowedOtsu):
    """Concept-residual cue ``||z - u V_s|| / ||z||`` under windowed Otsu.

    Same threshold rule, window and hard filter as :class:`OWTTTGate`, so the two
    differ only in the cue. The threshold comes from the stream, so the gate needs no
    calibration set.
    """

    kind: str = "adaptive"
    art: DictArtifact | None = None
    fac: coders.NNLSFactors | None = field(default=None, repr=False)
    channel: str = "ratio"
    eps: float = 1e-6

    def cue(self, z, logits):
        return RatioGate(art=self.art, fac=self.fac, channel=self.channel,
                         eps=self.eps).competence(z)


@dataclass
class EntropyOtsuGate(_WindowedOtsu):
    """Prediction entropy under the same windowed Otsu threshold as :class:`AdaptiveGate`.

    Entropy lies in ``[0, ln C]``, so the cue is divided by ``ln C`` to fit the
    ``[0, 1]`` search grid. Scaling by a constant scales both variance terms equally
    and preserves the argmin, so this is an exact reparameterisation. The cue reads the
    adapting model's logits.
    """

    kind: str = "entropy_otsu"
    n_classes: int = 1000

    def cue(self, z, logits):
        import math

        return B.entropy(logits) / math.log(max(2, self.n_classes))


@dataclass
class OWTTTGate(_Base):
    """OWTTT's strong-OOD filter (Li et al., ICCV 2023, arXiv:2308.09942) as a gate.

    Source prototypes ``p_k`` are L2-normalised class means of source features, fixed
    during adaptation (Eq. 1). The score is ``os_i = 1 - max_k <f(x_i), p_k>`` under
    cosine similarity (Eq. 2), oriented high = more OOD. ``tau*`` is the
    :func:`otsu_threshold` split of the last ``Nm = 512`` scores (Eq. 3), and a sample
    is rejected iff ``os_i > tau*``. Only the filter is reproduced; adaptation is the
    same Tent update used with every other gate.
    """

    kind: str = "owttt"
    #: [C, d] L2-normalised source class prototypes; set by :meth:`init_prototypes`
    protos: torch.Tensor | None = field(default=None, repr=False)
    window: int = 512
    grid: float = 0.01
    _buf: torch.Tensor | None = field(default=None, repr=False)

    def init_prototypes(self, z: torch.Tensor, y: torch.Tensor) -> "OWTTTGate":
        """Class means of source features (Eq. 1), L2-normalised, then frozen."""
        zf = z.detach().float()
        classes = sorted(int(c) for c in torch.unique(y))
        P = torch.stack([zf[y == c].mean(0) for c in classes])
        object.__setattr__(self, "protos", torch.nn.functional.normalize(P, dim=1))
        object.__setattr__(self, "_buf", None)
        return self

    def ood_score(self, z: torch.Tensor) -> torch.Tensor:
        if self.protos is None:
            raise ValueError("OWTTTGate needs init_prototypes() first")
        zn = torch.nn.functional.normalize(z.detach().float(), dim=1)
        return 1.0 - (zn @ self.protos.to(zn.device).T).max(dim=1).values

    def tau_star(self) -> float:
        """Eq. 3 via :func:`otsu_threshold`, the same rule as :class:`AdaptiveGate`."""
        return otsu_threshold(self._buf, self.grid) if self._buf is not None \
            else float("inf")

    def weights(self, z: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        os = self.ood_score(z)
        tau = self.tau_star()                       # window as it stood before this batch
        buf = os.detach().cpu() if self._buf is None else \
            torch.cat([self._buf, os.detach().cpu()])[-self.window:]
        object.__setattr__(self, "_buf", buf)
        return (os <= tau).to(logits.dtype)         # hard filter, as published

    def score(self, z, logits, is_id):
        return 1.0 - self.weights(z, logits)

    def mask(self, scores, q=None, tau=None):
        return torch.ones_like(scores, dtype=torch.bool)


def make_gate(kind: GateKind, art: DictArtifact | None = None, seed: int = 0, **kw) -> Gate:
    if kind == "none":
        return NoGate(seed=seed)
    if kind == "entropy":
        return EntropyGate(seed=seed)
    if kind == "uact":
        return RatioGate(kind="uact", art=art, seed=seed, tau_H=None, **kw)
    if kind == "dual":
        return RatioGate(kind="dual", art=art, seed=seed, **kw)
    if kind == "soft_mass":
        return SoftGate(kind="soft_mass", art=art, seed=seed, tau_H=None, **kw)
    if kind == "soft_dual":
        return SoftGate(kind="soft_dual", art=art, seed=seed, **kw)
    if kind == "owttt":
        return OWTTTGate(seed=seed, **kw)
    if kind == "adaptive":
        return AdaptiveGate(art=art, seed=seed, **kw)
    if kind == "entropy_otsu":
        return EntropyOtsuGate(seed=seed, **kw)
    if kind == "oracle":
        return OracleGate(seed=seed)
    if kind == "antioracle":
        return AntiOracleGate(seed=seed)
    if kind == "random":
        return RandomGate(seed=seed)
    raise ValueError(kind)


def entropy_threshold(n_classes: int, factor: float = 0.4) -> float:
    """``E0 = factor * ln C``, the EATA/SAR entropy filter threshold."""
    import math

    return factor * math.log(n_classes)


def demo() -> None:
    """Check AND semantics, quantile counts, soft weights and the Otsu threshold."""
    import numpy as np

    from ..common import env
    from ..common.paths import dicts_root
    from ..dicts.artifact import DictArtifact

    dev = env.device()
    art = DictArtifact.load(dicts_root() / "face-lam1-k16-s0-layer4-y10.pt")
    g = torch.Generator(device="cpu").manual_seed(0)
    z = (torch.rand(96, 512, generator=g) * 4.0).to(dev)
    logits = (torch.randn(96, 10, generator=g) * 2.0).to(dev)

    # ``u_l1`` is -sum(U), a negatively oriented channel with tau < 0.
    uact = RatioGate(kind="uact", art=art, channel="u_l1")
    ua = uact.competence(z)
    H = B.entropy(logits)
    tau_u, tau_H = float(np.quantile(ua.cpu(), 0.6)), float(np.quantile(H.cpu(), 0.6))
    s_u, s_H = float(ua.std().cpu()), float(H.std().cpu())

    dual = RatioGate(kind="dual", art=art, channel="u_l1", tau_u=tau_u, tau_H=tau_H,
                     scale_u=s_u, scale_H=s_H)
    got = dual.mask(dual.score(z, logits, None), tau=0.0)
    want = (ua < tau_u) & (H < tau_H)
    assert torch.equal(got, want), f"dual gate is not the AND: {(got ^ want).sum().item()} differ"

    single = RatioGate(kind="uact", art=art, channel="u_l1",
                       tau_u=tau_u, tau_H=None, scale_u=s_u)
    assert torch.equal(single.mask(single.score(z, logits, None), tau=0.0), ua < tau_u)
    assert tau_u < 0, "u_l1 is negatively oriented, so tau_u should be < 0"

    # Quantile mode admits the same count for every gate.
    for q in (0.3, 0.5, 0.7):
        k = max(1, int(round(q * 96)))
        for gate in (NoGate(), EntropyGate(), single, dual):
            sc = gate.score(z, logits, torch.ones(96, dtype=torch.bool, device=dev))
            n = int(gate.mask(sc, q=q).sum())
            assert gate.kind == "none" or n == k, f"{gate.kind} admitted {n} at q={q}, want {k}"

    # Scoring against the frozen dictionary creates no gradient path.
    z_grad = z.clone().requires_grad_(True)
    dual.score(z_grad, logits, None)
    assert z_grad.grad is None
    # --- soft gate ---
    soft = SoftGate(art=art, channel="u_l1", tau_u=tau_u, tau_H=tau_H, scale_u=s_u, scale_H=s_H, temp=1.0)
    w = soft.weights(z, logits)
    assert w.min() >= 0.0 and w.max() <= 1.0, (float(w.min()), float(w.max()))
    # the product is the AND: a sample failing both channels gets a small weight
    worst = (ua > tau_u) & (H > tau_H)
    if worst.any():
        assert float(w[worst].max()) < 0.25, float(w[worst].max())
    # temp -> 0 recovers the hard indicator
    w0 = SoftGate(art=art, channel="u_l1", tau_u=tau_u, tau_H=tau_H, scale_u=s_u, scale_H=s_H,
                  temp=1e-4).weights(z, logits)
    assert torch.equal(w0 > 0.5, want), "zero-temperature limit is not the hard gate"
    # rate matching hits its target
    for target in (0.3, 0.5, 0.7):
        wm = SoftGate(art=art, channel="u_l1", tau_u=tau_u, tau_H=tau_H, scale_u=s_u, scale_H=s_H,
                      temp=1.0, match_rate=target).weights(z, logits)
        assert abs(float(wm.mean()) - target) < 0.02, (target, float(wm.mean()))
    # --- tau*, shared by AdaptiveGate and OWTTTGate ---
    g2 = torch.Generator().manual_seed(3)
    bimodal = torch.cat([torch.rand(400, generator=g2) * 0.2 + 0.1,
                         torch.rand(200, generator=g2) * 0.2 + 0.6])
    t = otsu_threshold(bimodal)
    # The unweighted objective puts the cut at the upper edge of the lower cluster;
    # the split separates the two modes exactly.
    assert 0.29 <= t < 0.6, f"tau* landed at {t:.3f}, outside the gap between the modes"
    assert int((bimodal <= t).sum()) == 400, f"tau*={t:.3f} split {(bimodal <= t).sum()}/400"
    assert otsu_threshold(torch.rand(4)) == float("inf"), "a short window admits all"
    # tau* comes from the window before the batch enters, so the first batch admits all.
    ad = AdaptiveGate(art=art, fac=coders.NNLSFactors.build(art.W.to(dev).float()))
    assert float(ad.weights(z, logits).mean()) == 1.0
    assert ad._buf is not None and len(ad._buf) == 96

    print("gates: ok: dual is exactly the AND, matched counts in quantile mode, "
          "no grad leak; soft gate in [0,1], product=AND, temp->0 recovers hard, "
          "rate matching within 0.02; tau* splits a bimodal window and admits "
          "everything until the window fills")


if __name__ == "__main__":
    demo()
