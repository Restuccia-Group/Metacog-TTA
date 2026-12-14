"""Stage 2: Tent on a contaminated stream under each gating strategy.

Each run adapts to one corruption for a fixed number of steps. Every batch holds
``round(pi * batch_size)`` OOD (NINCO) images and corrupted ID for the rest, sampled
with replacement.

The competence monitor is a frozen copy of the backbone with BN in eval mode, separate
from the adapting model, so its cue depends only on the image and matches the regime
the dictionary was fit in. Entropy cues read the adapting model; ``entropy_gate_frozen``
reads the monitor as a matched control. One grad-enabled forward of the adapting model
per batch gives both the entropy scores and the Tent loss, and
:meth:`Harness.check_single_forward` asserts that its logits equal the no-grad ones.

One model serves the whole grid: it is restored from a snapshot and given a fresh
optimizer before each run.

Two accuracies are reported: the online mean over the last ten batches on ID samples,
and a contamination-free pass over the whole corrupted-ID arm. Under batch-statistic
BN the online number depends on pi; the second is comparable across pi.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..cache import images as IMG
from ..common import env
from ..common.seeding import seed_all
from ..data.streams import ArmSpec, normalize_batch
from ..dicts import coders
from ..dicts.artifact import DictArtifact
from ..monitors import baselines as B
from . import gates as G
from . import tent

#: Fixed permutation for the contamination-free eval. BN uses batch statistics, so
#: batch composition alone moves accuracy by about 2 points.
EVAL_PERM_SEED = 12345
#: ``mass_*`` gates threshold the ``channel`` summary of the NNLS code (default
#: ``ratio``, ``||R|| / ||Z||``). ``soft_*`` are the multiplicative-conjunction gates,
#: whose zero-temperature limit is the hard gate. ``oracle`` admits exactly the ID
#: samples using the ground-truth mask; it is a perfect ID filter, and a real gate can
#: still reach higher accuracy.
STRATEGIES = ("no_gate", "entropy_gate", "mass_gate", "dual_gate",
              "soft_mass_gate", "soft_dual_gate", "oracle")
_GATE_KIND = {"no_gate": "none", "entropy_gate": "entropy",
              "entropy_gate_frozen": "entropy", "entropy_gate_e0": "entropy",
              "entropy_otsu_gate": "entropy_otsu",
              "owttt_gate": "owttt", "adaptive_gate": "adaptive",
              "mass_gate": "uact", "dual_gate": "dual", "oracle": "oracle",
              "soft_mass_gate": "soft_mass", "soft_dual_gate": "soft_dual"}
SOFT = ("soft_mass_gate", "soft_dual_gate")
#: Competence cues come from the frozen monitor and entropy from the adapting model,
#: except in the ``entropy_gate_frozen`` control, which reads entropy from the monitor.
NEEDS_COMPETENCE = ("mass_gate", "dual_gate", "soft_mass_gate", "soft_dual_gate",
                    "owttt_gate", "adaptive_gate")
FROZEN_ENTROPY = ("entropy_gate_frozen",)


def build_stream(id_pool, ood_pool, id_y, pi, batch_size, n_batches, seed):
    """``n_batches`` batches of exact composition, sampled with replacement.

    ``round(pi * batch_size)`` OOD and the rest ID in every batch, shuffled within
    the batch. Exact composition gives leakage and rejection rates constant
    denominators.
    """
    g = torch.Generator().manual_seed(seed)
    n_ood = int(round(pi * batch_size))
    n_id = batch_size - n_ood
    for _ in range(n_batches):
        i = torch.randint(len(id_pool), (n_id,), generator=g)
        o = torch.randint(len(ood_pool), (n_ood,), generator=g)
        xs = [id_pool[int(k)] for k in i] + [ood_pool[int(k)] for k in o]
        ys = [int(id_y[int(k)]) for k in i] + [-1] * n_ood
        perm = torch.randperm(batch_size, generator=g)
        x = torch.from_numpy(np.stack([xs[int(p)] for p in perm]))
        y = torch.tensor([ys[int(p)] for p in perm], dtype=torch.int64)
        yield x, y, y >= 0


class Harness:
    """Holds the one adapting model, the frozen dictionary factors, and the caches."""

    def __init__(self, head: nn.Linear, art: DictArtifact, bn_mode: str = "affine",
                 y_map: torch.Tensor | None = None):
        import torchvision

        dev = env.device()
        model = torchvision.models.resnet34(
            weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(dev)
        if env.channels_last():
            model = model.to(memory_format=torch.channels_last)
        self.model, self.params = tent.configure_bn(model, mode=bn_mode)
        self.g = nn.Sequential(*list(self.model.children())[:-2])
        self.head = head.to(dev).eval()
        for p in self.head.parameters():
            p.requires_grad_(False)
        self.snap = tent.snapshot(self.model)

        # Competence monitor: a second copy with BN on its stored running statistics
        # and nothing trainable, the network the dictionary was fit through. With
        # bn_mode="eval" the adapting model is already frozen, so the two share one model.
        if bn_mode == "eval":
            self.mon, self.mon_g = self.model, self.g
        else:
            mon = torchvision.models.resnet34(
                weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1).to(dev)
            if env.channels_last():
                mon = mon.to(memory_format=torch.channels_last)
            self.mon, _ = tent.configure_bn(mon, mode="eval")
            self.mon_g = nn.Sequential(*list(self.mon.children())[:-2])

        self.art = art
        self.fac = coders.NNLSFactors.build(art.W.to(dev).float())
        self.n_classes = head.out_features
        # Arms store compact ID labels (0..C-1); y_map sends them into the head's
        # output index space (ImageNet indices for a 1000-way head).
        self.y_map = None if y_map is None else y_map.cpu()
        self._pools: dict[str, tuple] = {}
        self._checked_single_forward = False
        # --- monitor cache, one (seed, pi, corruption) cell at a time ---
        # ``build_stream`` is seeded by ``seed`` alone, so every strategy in a cell sees
        # identical batches and the frozen monitor's output is computed once per cell.
        # Each cache hit is checked against a checksum of the input batch.
        self._mon_key: tuple | None = None
        self._mon_cache: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        self.mon_hits = self.mon_misses = self.mon_skipped = 0
        # Each entry is 64 x (512 + n_classes) fp32 on GPU, about 0.39 MB at
        # n_classes=1000. 256 entries (~100 MB) cover a 200-step run; later steps
        # are recomputed.
        self.mon_cache_max = 256

    @torch.no_grad()
    def monitor(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(z, logits)`` from the frozen eval-BN copy, without gradients."""
        z, lg = tent.forward_with_features(self.mon, self.mon_g, self.head, x)
        return z.detach(), lg.detach()

    def monitor_cell(self, key: tuple) -> None:
        """Point the monitor cache at a new (seed, pi, corruption) cell."""
        if key != self._mon_key:
            self._mon_key = key
            self._mon_cache = []

    @torch.no_grad()
    def monitor_cached(self, x: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`monitor`, memoised within the current cell.

        Raises if the batch at ``step`` differs from the batch the entry was built from.
        """
        chk = float(x.detach().float().sum())
        if step < len(self._mon_cache):
            z, lg, chk0 = self._mon_cache[step]
            rel = abs(chk - chk0) / max(abs(chk0), 1.0)
            if rel > 1e-6:
                raise RuntimeError(
                    f"monitor cache mismatch at step {step} of cell {self._mon_key}: "
                    f"batch checksum {chk:.6g} != cached {chk0:.6g}; the stream differs "
                    "across strategies.")
            self.mon_hits += 1
            return z, lg
        z, lg = self.monitor(x)
        if len(self._mon_cache) < self.mon_cache_max:
            self._mon_cache.append((z, lg, chk))
            self.mon_misses += 1
        else:
            self.mon_skipped += 1
        return z, lg

    def source_prototypes(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Class-mean source features for OWTTT's prototype filter (its Eq. 1).

        Computed once on the clean ``fit`` arm through the frozen monitor, the same data
        and BN regime as the concept dictionary.
        """
        if getattr(self, "_protos", None) is None:
            dev = env.device()
            x_all, y, _ = self.pool(ArmSpec("id", None, None, "fit"))
            zs = []
            for i in range(0, len(x_all), 64):
                x = normalize_batch(
                    torch.from_numpy(np.ascontiguousarray(x_all[i : i + 64])).to(dev))
                zs.append(self.monitor(x)[0].cpu())
            object.__setattr__(self, "_protos", (torch.cat(zs), y.clone()))
        return self._protos

    def targets(self, y: torch.Tensor) -> torch.Tensor:
        """Compact ID labels mapped into the task head's output space."""
        if self.y_map is None:
            return y
        return self.y_map.to(y.device)[y.clamp_min(0)]

    def pool(self, spec: ArmSpec):
        key = spec.key()
        if key not in self._pools:
            self._pools[key] = IMG.load_arm_images(spec)
        return self._pools[key]

    def reset(self, lr: float):
        tent.restore(self.model, self.snap)
        # With bn_mode="eval" nothing is trainable, so there is no optimizer;
        # run_one uses it only when adapt is set.
        if not self.params:
            return None
        return torch.optim.SGD(self.params, lr=lr, momentum=0.9)

    def check_single_forward(self, x):
        """Assert the grad-enabled forward equals the no_grad one, once per process."""
        if self._checked_single_forward:
            return
        with torch.no_grad():
            _, a = tent.forward_with_features(self.model, self.g, self.head, x)
        _, b = tent.forward_with_features(self.model, self.g, self.head, x)
        d = (a - b.detach()).abs().max().item()
        assert d < 1e-5, f"grad and no_grad forwards differ by {d:.2e}; two passes required"
        self._checked_single_forward = True


def calibrate(h: Harness, corruptions, severity, pct: float, seed: int,
              frac: float = 0.8, channel: str = "ratio") -> dict:
    """Thresholds from the calib split, computed before adaptation.

    ``corruptions`` are the calibration corruptions; under leave-one-corruption-out
    (LOCO) these exclude the one under test. Each threshold is the ``pct`` percentile
    over clean plus corrupted ID calib images, and each scale is the standard deviation.

    Returns ``tau_u``/``scale_u`` for competence (frozen monitor), ``tau_H``/``scale_H``
    for entropy on the unadapted adapting model (batch-statistic BN, the regime the
    entropy and dual gates read at test time), and ``tau_H_mon``/``scale_H_mon`` for
    entropy on the monitor, used by ``entropy_gate_frozen``.
    """
    dev = env.device()
    tent.restore(h.model, h.snap)   # calibrate on the unadapted model
    ua_clean, ent_on, ent_mon = [], [], []
    specs = [ArmSpec("id", None, None, "calib")] + [
        ArmSpec("id", c, severity, "calib") for c in corruptions]
    for spec in specs:
        x_all, y, _ = h.pool(spec)
        idx = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(
            seed * 7919 + len(x_all)))[: max(2, int(round(frac * len(x_all))))]
        for i in range(0, len(idx), 64):
            j = idx[i : i + 64].numpy()
            x = normalize_batch(torch.from_numpy(np.ascontiguousarray(x_all[j])).to(dev))
            with torch.no_grad():
                z, lg = h.monitor(x)
                ent_mon.append(B.entropy(lg).cpu())
                _, lg_on = tent.forward_with_features(h.model, h.g, h.head, x)
                ent_on.append(B.entropy(lg_on).cpu())
                U = coders.code_nnls_fast(z.float(), h.fac).clamp_min(0)
                if channel == "u_active":
                    c = (U > 1e-6).sum(1).float()
                elif channel == "u_l1":
                    c = -U.sum(1)
                elif channel == "ratio":
                    R = z.float() - U @ h.fac.W
                    c = R.norm(dim=1) / (z.float().norm(dim=1) + 1e-12)
                else:
                    c = -U.norm(dim=1)
                ua_clean.append(c.cpu())
    ua = torch.cat(ua_clean).numpy()
    eo, em = torch.cat(ent_on).numpy(), torch.cat(ent_mon).numpy()
    return {
        "tau_u": float(np.percentile(ua, pct)), "scale_u": float(ua.std()) or 1.0,
        "tau_H": float(np.percentile(eo, pct)), "scale_H": float(eo.std()) or 1.0,
        "tau_H_mon": float(np.percentile(em, pct)),
        "scale_H_mon": float(em.std()) or 1.0,
        "calib_corruptions": ",".join(corruptions), "calib_pct": pct,
    }



@torch.no_grad()
def final_eval(h: Harness, spec: ArmSpec, batch_size: int, max_batches: int | None) -> dict:
    """Score the adapted model on the corrupted-ID arm, uncontaminated.

    The population is identical for every ``pi``. The arm is stored grouped by class,
    so it is shuffled with a fixed seed to give BN mixed-class batches.
    """
    dev = env.device()
    x_all, y, _ = h.pool(spec)
    order = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(EVAL_PERM_SEED))
    if max_batches is not None:
        order = order[: max_batches * batch_size]
    correct = total = 0
    hist = torch.zeros(h.n_classes)
    for i in range(0, len(order), batch_size):
        j = order[i : i + batch_size].numpy()
        x = normalize_batch(torch.from_numpy(np.ascontiguousarray(x_all[j])).to(dev))
        _, lg = tent.forward_with_features(h.model, h.g, h.head, x)
        pred = lg.argmax(-1).cpu()
        correct += int((pred == h.targets(y[j])).sum())
        total += len(j)
        hist += torch.bincount(pred, minlength=h.n_classes).float()
    marg = hist / hist.sum().clamp_min(1)
    return {
        "final_acc_clean_eval": correct / max(1, total),
        "final_eval_n": total,
        "pred_marginal_entropy": float(-(marg * (marg + 1e-12).log()).sum()),
        "n_classes_predicted": int((hist > 0).sum()),
    }


def run_one(h: Harness, strategy: str, pi: float, corruption: str, severity: int, seed: int,
            tau_u: float, tau_H: float, scale_u: float = 1.0, scale_H: float = 1.0,
            tau_H_mon: float | None = None, scale_H_mon: float = 1.0,
            lr: float = 2.5e-4, q: float | None = None,
            batch_size: int = 64, n_batches: int = 50, adapt: bool = True,
            final_eval_batches: int | None = 20,
            channel: str = "ratio", temp: float = 1.0,
            eval_every: int = 0, probe_eval_batches: int = 20,
            ) -> tuple[dict, pd.DataFrame]:
    """One (strategy, pi, corruption, seed) run.  Returns ``(summary, trajectory)``."""
    seed_all(seed)
    dev = env.device()
    h.monitor_cell((seed, pi, corruption, severity, channel))
    opt = h.reset(lr)
    assert opt is not None or not adapt, \
        "adapt=True but the harness has no trainable parameters"
    id_spec = ArmSpec("id", corruption, severity, "test")
    ood_spec = ArmSpec("ood_ninco", corruption, severity, "test")
    x_id, y_id, _ = h.pool(id_spec)
    x_ood, _, _ = h.pool(ood_spec)

    kw: dict = {}
    if strategy in ("mass_gate", "soft_mass_gate"):
        kw = {"tau_u": tau_u, "channel": channel, "scale_u": scale_u}
    elif strategy in ("dual_gate", "soft_dual_gate"):
        kw = {"tau_u": tau_u, "tau_H": tau_H, "channel": channel,
              "scale_u": scale_u, "scale_H": scale_H}
    if strategy == "owttt_gate":
        kw = {}
    if strategy == "adaptive_gate":
        kw = {"channel": channel}
    if strategy == "entropy_otsu_gate":
        # ln C normalises the cue into the [0,1] grid otsu_threshold searches.
        kw = {"n_classes": h.n_classes}
    if strategy in SOFT:
        kw["temp"] = temp
        # Match the soft gate's mean weight to the hard gate's admission rate q.
        if q is not None:
            kw["match_rate"] = q
    gate = G.make_gate(_GATE_KIND[strategy], art=h.art, seed=seed, **kw)
    is_soft = strategy in SOFT or strategy in ("owttt_gate", "adaptive_gate",
                                               "entropy_otsu_gate")
    frozen_entropy = strategy in FROZEN_ENTROPY
    needs_monitor = strategy in NEEDS_COMPETENCE or frozen_entropy
    if isinstance(gate, (G.RatioGate, G.AdaptiveGate)):
        object.__setattr__(gate, "fac", h.fac)  # frozen W, shared across every run
    if isinstance(gate, G.OWTTTGate):
        zp, yp = h.source_prototypes()
        gate.init_prototypes(zp, yp)
    # Fixed-tau threshold per strategy; a strategy missing from the table raises.
    #   uact/dual/mass : RatioGate scores are pre-normalised, so the cut is 0.0
    #   oracle         : the score is in {0, 1}, so any cut inside the interval works
    #   soft_*         : SoftGate reads tau_u/tau_H from kwargs
    #   windowed gates : owttt, adaptive and entropy_otsu set their own Otsu threshold
    #   no_gate        : admits everything
    #   entropy        : tau_H, calibrated on the adapting model at the same percentile
    #                    and on the same calib set as tau_u
    #   entropy_e0     : EATA/SAR's E0 = 0.4 ln C
    #   entropy_frozen : tau_H_mon, since its scores come from the monitor
    _FIXED_TAU = {"no_gate": None, "oracle": 0.5,
                  "entropy_gate": tau_H,
                  "entropy_gate_e0": G.entropy_threshold(h.n_classes),
                  "entropy_gate_frozen": tau_H_mon,
                  "uact_gate": 0.0, "dual_gate": 0.0, "mass_gate": 0.0,
                  "soft_mass_gate": None, "soft_dual_gate": None,
                  "owttt_gate": None, "adaptive_gate": None,
                  "entropy_otsu_gate": None,
                  "antioracle": 0.5, "random": 0.5}
    if q is None and strategy not in _FIXED_TAU:
        raise KeyError(f"no fixed-tau rule for strategy {strategy!r}")
    tau = None if q is not None else _FIXED_TAU[strategy]

    rows = []
    n_adm_id = n_adm_ood = n_tot_id = n_tot_ood = 0
    for step, (xb, yb, is_id) in enumerate(
            build_stream(x_id, x_ood, y_id, pi, batch_size, n_batches, seed)):
        x = normalize_batch(xb.to(dev, non_blocking=True))
        yb, is_id = yb.to(dev), is_id.to(dev)
        if step == 0:
            h.check_single_forward(x)

        # One grad-enabled forward through the adapting model gives the pre-update
        # logits for the Tent loss, the entropy cue and the accuracy probe.
        z, logits = tent.forward_with_features(h.model, h.g, h.head, x)
        # Competence cues come from a no-grad forward through the frozen monitor, so
        # they depend on the image alone.
        z_mon, lg_mon = (h.monitor_cached(x, step) if needs_monitor
                         else (z.detach(), logits.detach()))
        zg = z_mon                                              # competence: frozen
        lgg = lg_mon if frozen_entropy else logits.detach()     # entropy: live
        with torch.no_grad():
            if is_soft:
                w = gate.weights(zg, lgg)
                mask = w > 0.5  # reported only; the update uses the weights
            else:
                w = None
                mask = gate.mask(gate.score(zg, lgg, is_id), q=q, tau=tau)
            pred = logits.detach().argmax(-1)
            idm = is_id.bool()
            acc = (float((pred[idm] == h.targets(yb[idm])).float().mean())
                   if int(idm.sum()) else float("nan"))
            ent_probe = float(B.entropy(logits.detach()).mean())

        out = tent.StepOut(float("nan"), int(mask.sum()), False, logits.detach(), z.detach())
        if adapt:
            out = tent.entropy_update(opt, logits, z, mask=mask, weights=w)

        # Admission is probability mass for a soft gate and a count for a hard one;
        # the two agree when w is an indicator.
        adm = w if w is not None else mask.float()
        n_adm_id += float((adm * idm.float()).sum())
        n_adm_ood += float((adm * (~idm).float()).sum())
        n_tot_id += int(idm.sum())
        n_tot_ood += int((~idm).sum())
        rows.append({"step": step, "batch_acc_id": acc, "n_admitted": out.n_admitted,
                     "loss": out.loss, "mean_entropy": ent_probe})
        # Periodic contamination-free probe on the same ID arm, comparable across
        # steps and strategies. It runs without gradients and BN keeps no running
        # statistics, so it leaves the run unchanged.
        if eval_every and (step + 1) % eval_every == 0:
            rows[-1]["eval_acc"] = final_eval(
                h, id_spec, batch_size, probe_eval_batches)["final_acc_clean_eval"]

    traj = pd.DataFrame(rows)
    tail = traj.batch_acc_id.iloc[-10:]
    summary = {
        "seed": seed, "pi": pi, "strategy": strategy, "corruption": corruption,
        "gate_reads": ("monitor+online" if strategy in ("dual_gate", "soft_dual_gate")
                       else "monitor" if needs_monitor
                       else "online"),
        "severity": severity, "q": q, "tau_u": tau_u, "tau_H": tau_H, "lr": lr,
        "scale_u": scale_u, "scale_H": scale_H,
        "channel": channel,
        "n_batches": n_batches, "batch_size": batch_size, "adapt": adapt,
        "soft": is_soft, "temp": temp if is_soft else None,
        # mean over the last ten batches, ID samples only
        "final_acc_id": float(tail.mean()),
        "final_acc_id_sd": float(tail.std(ddof=1)),
        "ood_leakage": n_adm_ood / max(1, n_tot_ood),
        "id_rejection_rate": 1.0 - n_adm_id / max(1, n_tot_id),
        "admit_rate": float(traj.n_admitted.mean()) / batch_size,
        "admit_rate_id": n_adm_id / max(1, n_tot_id),
        "mean_entropy": float(traj.mean_entropy.mean()),
        "steps_taken": int(traj.loss.notna().sum()),
    }
    # In fixed-tau mode the oracle has zero OOD leakage and zero ID rejection. A
    # quantile budget can force it to admit OOD or drop ID, so the check is fixed-tau only.
    if strategy == "oracle" and q is None:
        assert summary["ood_leakage"] == 0.0, \
            f"oracle leaked {summary['ood_leakage']:.4f} OOD"
        if n_tot_id:
            assert abs(summary["id_rejection_rate"]) < 1e-12, \
                f"oracle rejected {summary['id_rejection_rate']:.4f} of ID"

    summary.update(final_eval(h, id_spec, batch_size, final_eval_batches))
    return summary, traj.assign(seed=seed, pi=pi, strategy=strategy, corruption=corruption)
