"""Stage 1: score monitoring cues on competence, corruption and correctness axes.

Each seed resamples the per-class fit slice the dictionaries are fit on and an
80% subsample of every test arm. The dictionary optimizer (NNDSVD init, full-batch
Adam) is deterministic, so seed variation comes from the data. ``AUROC_2`` is
computed on the pooled ID arms (clean plus each corruption); ``auroc2_cell`` and
``auroc2_clean`` are the within-arm values. Each metric is reduced to its worst
corruption cell per seed, then summarised as mean and SD across seeds.

    python -m experiments.scripts.10_stage1 --n-seeds 20
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from ..cache.activations import cache_arm, load_arm
from ..common import env
from ..common.paths import results_root
from ..data.streams import ArmSpec
from ..dicts import registry
from ..eval import inference as INF
from ..eval import metacognition as MC
from ..eval import monitor_bank
from ..eval.stats import auroc
from ..models import heads
from . import stage_common as SC

#: Direction of "worst" per metric: competence and correctness are better high, so
#: the worst cell is the min; corruption sensitivity is better low, so it is the max.
WORST = {"auroc_semantic": "min", "auroc_corruption": "max", "auroc2": "min",
         "auroc2_cell": "min"}


def headline_monitors(face: str, tag: str, probe: str, rank: int) -> list[str]:
    """Monitor keys reported in Stage 1.

    Fluency cues: ``entropy|h1000`` and ``msp|h1000``. Deliberate cues: the residual
    ratio ``||r||/||z||`` under NNLS for the FACE, NMF (CRAFT stand-in) and PCA
    dictionaries, and ``proto|source``, the OWTTT class-mean prototype distance
    (Li et al. 2023). The random dictionary under the same cue is the null.
    ``rank`` is the run's ``--rank``.
    """
    d = lambda k: SC.dict_name(k, tag, rank)  # noqa: E731
    return [
        "entropy|h1000", "msp|h1000",
        f"{face}|nnls|ratio",
        f"{d('nmf-lam0')}|nnls|ratio",          # CRAFT stand-in
        f"{d('pca')}|nnls|ratio",
        "proto|source",
        f"{d('random')}|nnls|ratio",            # null
    ]


def subsample(n: int, frac: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed * 7919 + n)
    k = max(2, int(round(frac * n)))
    return torch.randperm(n, generator=g)[:k]


def main() -> int:
    ap = SC.common_args(argparse.ArgumentParser())
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--lams", nargs="+", type=float, default=[1.0],
                    help="FACE KL weights to fit")
    ap.add_argument("--test-frac", type=float, default=0.8)
    ap.add_argument("--principal-dim", type=int, default=256)
    ap.add_argument("--nmf-max-iter", type=int, default=4000)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    args = ap.parse_args()

    tag = SC.label_space_tag(args)
    fold = SC.loo_fold_for_run(args)
    model, taps, fc1000, _ = SC.setup(args.tap)
    class_idx = SC.id_class_indices(args)
    sliced = heads.restricted_head(fc1000, class_idx)
    probe_for_bank = SC.load_probe(tag)          # the bank also scores probe-head cues
    task, probe_key, y_map = SC.task_head(args, fc1000, class_idx, tag)
    n_alt = task.out_features
    print(f"task head: {probe_key} ({n_alt}-way), correctness scored against "
          f"{'ImageNet indices' if y_map is not None else 'compact ID labels'}")

    specs = SC.arm_specs(args)
    arms = SC.ensure_cached(specs, taps, fc1000, batch_size=args.batch_size, verbose=False)
    face_ref = SC.dict_name("face-lam1", tag, args.rank)
    keep = set(headline_monitors(face_ref, tag, probe_key, args.rank))
    out = results_root()
    # Output names encode label space, task head, severity and rank, so resumed runs
    # only append to a partial with the same settings.
    sev_tag = "s" + "_".join(str(v) for v in args.severities)
    run_tag = f"{tag}-{args.task_head}-{sev_tag}-k{args.rank}"
    part = out / f"stage1_monitors-{run_tag}-partial.csv"

    id_arm_names = ["id_clean"] + [f"id_{c}_s{s}" for c in args.corruptions for s in args.severities]

    done: set[int] = set()
    if args.resume and part.exists():
        done = set(pd.read_csv(part).seed.unique().tolist())
        print(f"resuming: seeds already present = {sorted(done)}")
    elif not args.resume:
        # Per-seed writes append, so start from an empty partial.
        part.unlink(missing_ok=True)

    for seed in range(args.n_seeds):
        if seed in done:
            continue
        fit_spec = ArmSpec("id", None, None, "fit", fold, args.limit_per_class, fit_seed=seed)
        cache_arm(fit_spec, taps, fc1000, batch_size=args.batch_size, verbose=False)
        _fit = load_arm(fit_spec)
        Z_fit, y_fit = _fit["z"], _fit["y"]

        arts = registry.build_all(
            Z_fit, model, taps.h_from_vec,
            ranks=(args.rank,), lams=tuple(args.lams), seeds=(0,),
            steps=args.steps, tap=args.tap, label_space=tag,
            nmf_max_iter=args.nmf_max_iter, verbose=False,
        )
        bank = monitor_bank.MonitorBank(
            fc_1000=fc1000, head_probe=probe_for_bank, head_sliced=sliced,
            class_idx=class_idx, dicts=arts,
        ).fit_reference(Z_fit, principal_dim=args.principal_dim, y_fit=y_fit)

        scored: dict[str, dict[str, torch.Tensor]] = {}
        subsets: dict[str, torch.Tensor] = {}
        for name, payload in arms.items():
            if name in ("fit", "calib"):
                continue
            idx = subsample(payload["z"].shape[0], args.test_frac, seed)
            subsets[name] = idx
            s = bank.scores(payload["z"][idx], payload["logits1000"][idx])
            # Check that every reported monitor is in the bank.
            if missing := keep - set(s):
                raise SystemExit(f"monitors absent from the bank: {sorted(missing)}")
            scored[name] = {k: v for k, v in s.items() if k in keep}
        env.empty_cache()

        # --- per-arm correctness ---
        # The within-arm AUROC_2 holds the arm fixed, so it measures correctness
        # separately from corruption detection (pooled arms differ in accuracy).
        arm_correct: dict[str, torch.Tensor] = {}
        for name in id_arm_names:
            if name not in scored:
                continue
            payload, idx = arms[name], subsets[name]
            y = payload["y"][idx]
            with torch.no_grad():
                lg = task(payload["z"][idx].to(env.device()).float()).cpu()
            arm_correct[name] = MC.correctness(lg, SC.map_targets(y, y_map))

        # --- competence and corruption, per cell ---
        rows = []
        for dom in args.ood:
            for c in args.corruptions:
                for s_lvl in args.severities:
                    idc, oodc = f"id_{c}_s{s_lvl}", f"{dom}_{c}_s{s_lvl}"
                    if idc not in scored or oodc not in scored:
                        continue
                    for mon in scored[idc]:
                        rows.append({
                            "seed": seed, "monitor": mon, "corruption": c, "severity": s_lvl,
                            "ood_domain": dom,
                            "auroc_semantic": auroc(scored[oodc][mon], scored[idc][mon]),
                            "auroc_corruption": auroc(scored[idc][mon], scored["id_clean"][mon]),
                            "auroc_clean_sanity": auroc(scored[f"{dom}_clean"][mon],
                                                        scored["id_clean"][mon])
                            if f"{dom}_clean" in scored else np.nan,
                            "auroc2_cell": MC.type2_auroc(scored[idc][mon],
                                                          arm_correct[idc])
                            if idc in arm_correct else np.nan,
                            "auroc2_clean": MC.type2_auroc(scored["id_clean"][mon],
                                                           arm_correct["id_clean"])
                            if "id_clean" in arm_correct else np.nan,
                            "acc_cell": float(arm_correct[idc].float().mean())
                            if idc in arm_correct else np.nan,
                        })

        # --- correctness, pooled over every ID arm ---
        pooled_scores: dict[str, list[torch.Tensor]] = {}
        pooled_correct: list[torch.Tensor] = []
        for name in id_arm_names:
            if name not in scored:
                continue
            y = arms[name]["y"][subsets[name]]
            pooled_correct.append(arm_correct[name])
            for mon, sc in scored[name].items():
                pooled_scores.setdefault(mon, []).append(sc[y >= 0])
        correct = torch.cat(pooled_correct)
        acc = float(correct.float().mean())
        d_obj = MC.dprime_mafc_equivalent(acc, n_alt)
        meta = []
        for mon, parts in pooled_scores.items():
            a2 = MC.type2_auroc(torch.cat(parts), correct)
            md = np.sqrt(2.0) * MC._z(a2) if np.isfinite(a2) else np.nan
            meta.append({"seed": seed, "monitor": mon, "auroc2": a2,
                         "p_correct": acc, "dprime": d_obj, "meta_dprime": md,
                         "m_ratio": md / d_obj if d_obj > 1e-9 else np.nan})

        frame = pd.DataFrame(rows).merge(pd.DataFrame(meta), on=["seed", "monitor"], how="left")
        frame.to_csv(part, mode="a", header=not part.exists(), index=False)
        print(f"  seed {seed:2d}/{args.n_seeds - 1}  fit n={Z_fit.shape[0]}  dicts={len(arts)}  "
              f"acc={acc:.4f}  d'={d_obj:.3f}  rows={len(frame)}", flush=True)
        del arts, bank, scored
        env.empty_cache()

    table = pd.read_csv(part)
    # Run-tagged copy plus the untagged one the figures read by default.
    table.to_csv(out / f"stage1_monitors-{run_tag}.csv", index=False)
    table.to_csv(out / "stage1_monitors.csv", index=False)

    # --- worst cell, then summarise across seeds ---
    per_seed = INF.worst_cell(table, WORST)
    per_seed = per_seed.merge(
        table.groupby(["seed", "monitor"], as_index=False)[
            ["m_ratio", "p_correct", "auroc2_clean"]].first(),
        on=["seed", "monitor"], how="left")
    summary = (per_seed.groupby("monitor")
               .agg(**{f"{k}_{s}": (k, s)
                       # auroc2_clean is constant across cells and comes from the
                       # .first() merge above.
                       for k in ("auroc_semantic", "auroc_corruption", "auroc2",
                                 "auroc2_cell", "auroc2_clean", "m_ratio")
                       for s in ("mean", "std")},
                    n_seeds=("seed", "nunique"))
               .reset_index().sort_values("auroc_semantic_mean", ascending=False))
    summary.to_csv(out / f"stage1_summary-{run_tag}.csv", index=False, float_format="%.6g")
    summary.to_csv(out / "stage1_summary.csv", index=False, float_format="%.6g")

    print(f"\n-- worst-cell means over {table.seed.nunique()} seeds --")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Paired tests across seeds: Wilcoxon signed-rank, Holm-Bonferroni corrected.
    family = INF.stage1_family(face_ref, tag, probe_key)
    res = INF.run_family(per_seed, family)

    # Equivalence of the residual cue to other deliberate cues: TOST (Wilcoxon) on
    # the per-seed worst-cell AUROC_sem difference, over a grid of margins.
    piv = INF.worst_cell(per_seed, {"auroc_semantic": "min"}, by=("seed", "monitor")) \
             .pivot_table(index="seed", columns="monitor", values="auroc_semantic")
    eq_rows = []
    for name, a, b in [
        ("residual vs OWTTT prototypes", f"{face_ref}|nnls|ratio", "proto|source"),
        ("residual vs NMF (CRAFT)", f"{face_ref}|nnls|ratio",
         f"{SC.dict_name('nmf-lam0', tag, args.rank)}|nnls|ratio"),
        ("residual vs PCA", f"{face_ref}|nnls|ratio",
         f"{SC.dict_name('pca', tag, args.rank)}|nnls|ratio"),
    ]:
        if a not in piv.columns or b not in piv.columns:
            continue
        diff = piv[a] - piv[b]
        for delta in (0.01, 0.02, 0.03, 0.05, 0.10):
            t = INF.tost_wilcoxon(diff, delta=delta)
            eq_rows.append({"name": name, "a": a, "b": b, "delta": delta,
                            "mean_diff": diff.mean(), "median_diff": diff.median(),
                            "p_tost": t["p_tost"], "equivalent": t["equivalent"],
                            "n_seeds": len(diff)})
    if eq_rows:
        eq = pd.DataFrame(eq_rows)
        eq.to_csv(out / f"stage1_equivalence-{run_tag}.csv", index=False, float_format="%.6g")
        eq.to_csv(out / "stage1_equivalence.csv", index=False, float_format="%.6g")
        print("\nTOST equivalence of the residual to other deliberate cues, per margin:")
        print(eq.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    res.to_csv(out / f"stage1_hypotheses-{run_tag}.csv", index=False, float_format="%.6g")
    res.to_csv(out / "stage1_hypotheses.csv", index=False, float_format="%.6g")
    print("\nPaired tests across seeds (Wilcoxon signed-rank, Holm-Bonferroni):")
    cols = ["name", "metric", "median_a", "median_diff", "rank_biserial", "p", "p_holm", "reject_h0"]
    print(res[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nsaved -> {out / 'stage1_monitors.csv'}, {out / 'stage1_summary.csv'}, "
          f"{out / 'stage1_hypotheses.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
