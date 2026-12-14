"""Stage 2: gated Tent on a stream contaminated with OOD samples at rate pi.

    python -m experiments.scripts.11_stage2 --mode fixed --tau-pct 90 --calib loco
    python -m experiments.scripts.11_stage2 --mode quantile --q 0.5

``--mode fixed`` thresholds at a tau calibrated leave-one-corruption-out, so the
deployment corruption is excluded from calibration. ``--mode quantile`` admits a
fixed fraction ``q`` of each batch and needs no calibration. Results are reduced
to the worst corruption cell per seed, then aggregated across seeds.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from ..common import env
from ..common.paths import dicts_root, results_root
from ..data.streams import ArmSpec
from ..dicts.artifact import DictArtifact
from ..eval import inference as INF
from ..tta import run_stage2 as R
from . import stage_common as SC

#: Worst cell = the corruption least favourable to each claim's direction.
WORST_ACC = {"final_acc_id": "min", "final_acc_clean_eval": "min"}
WORST_LEAK = {"ood_leakage": "max"}
#: ID rejection is reported beside OOD leakage, since the admission budget trades one
#: against the other.
WORST_REJ = {"id_rejection_rate": "max"}


def arm(strategy: str, pi: float) -> str:
    """The ``strategy@pi`` key that pairs rows across seeds (used by table and family)."""
    return f"{strategy}@{pi:g}"


RESIDUAL_VS_OWTTT = "Residual gate vs OWTTT gate"


def stage2_family(pi: float) -> list[INF.Comparison]:
    """Stage 2 paired tests across seeds at contamination rate ``pi``.

    Accuracy tests use ``final_acc_clean_eval``, the contamination-free pass over the
    corrupted-ID arm after adaptation.
    """
    A = "final_acc_clean_eval"
    return [
        INF.Comparison("Contamination lowers the accuracy of ungated Tent", "paired", A,
                       arm("no_gate", pi), arm("no_gate", 0.0), "less",
                       "does contamination lower accuracy?"),
        INF.Comparison("Entropy-gated Tent stays below uncontaminated Tent", "paired", A,
                       arm("entropy_gate", pi), arm("no_gate", 0.0), "less",
                       "does the entropy gate recover the uncontaminated accuracy?"),
        INF.Comparison("Soft residual gate beats no gate", "paired", A,
                       arm("soft_mass_gate", pi), arm("no_gate", pi), "greater",
                       "does the competence gate improve on no gating?"),
        INF.Comparison("Soft residual gate beats the entropy gate", "paired", A,
                       arm("soft_mass_gate", pi), arm("entropy_gate", pi), "greater",
                       "does the competence gate improve on the entropy gate?"),
        INF.Comparison("Adding entropy to the soft residual gate", "paired", A,
                       arm("soft_dual_gate", pi), arm("soft_mass_gate", pi), "greater",
                       "does adding entropy to the competence gate change accuracy?"),
        INF.Comparison("Soft residual gate admits less OOD than the entropy gate", "paired",
                       "ood_leakage", arm("soft_mass_gate", pi), arm("entropy_gate", pi),
                       "less", "does the competence gate admit fewer OOD samples?"),
        INF.Comparison("Entropy gate on a stream without OOD",
                       "paired", A, arm("entropy_gate", 0.0), arm("no_gate", 0.0), "less",
                       "does the entropy gate lower accuracy on a stream without OOD?"),
        # adaptive_gate and owttt_gate use the same windowed-Otsu rule.
        INF.Comparison("Residual gate beats the fixed-threshold entropy gate",
                       "paired", A, arm("adaptive_gate", pi), arm("entropy_gate", pi),
                       "greater",
                       "accuracy, adaptive_gate vs entropy_gate"),
        INF.Comparison(RESIDUAL_VS_OWTTT,
                       "paired", A, arm("adaptive_gate", pi), arm("owttt_gate", pi),
                       "two-sided",
                       "same Otsu rule, different cue; equivalence is tested by TOST (p_tost)"),
        INF.Comparison("Residual gate beats the entropy gate under the same Otsu rule",
                       "paired", A, arm("adaptive_gate", pi), arm("entropy_otsu_gate", pi),
                       "greater",
                       "concept cue vs entropy cue with the threshold rule fixed"),
        INF.Comparison("Entropy gate: Otsu threshold vs fixed threshold",
                       "paired", A, arm("entropy_otsu_gate", pi), arm("entropy_gate", pi),
                       "greater",
                       "effect of the threshold rule on the entropy gate"),
    ]


def main() -> int:
    ap = SC.common_args(argparse.ArgumentParser())
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--pis", nargs="+", type=float,
                    default=[0.0, 0.2, 0.4, 0.6, 0.8],
                    help="contamination rates pi to run")
    ap.add_argument("--strategies", nargs="+", default=list(R.STRATEGIES))
    ap.add_argument("--mode", default="fixed", choices=["quantile", "fixed"])
    ap.add_argument("--calib", default="loco", choices=["loco", "all"],
                    help="loco: calibrate tau on clean + the other corruptions; "
                         "all: on every corruption")
    ap.add_argument("--calib-corruptions", nargs="+", default=None,
                    help="corruption pool for tau calibration before the LOCO hold-out "
                         "(default: --corruptions)")
    ap.add_argument("--q", type=float, default=0.5, help="admission rate in quantile mode")
    ap.add_argument("--tau-pct", type=float, default=90.0,
                    help="fixed-tau percentile of the calibration ID scores")
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--temp", type=float, default=1.0,
                    help="soft-gate temperature in calib SD units (0 = hard gate)")
    ap.add_argument("--n-batches", type=int, default=50,
                    help="adaptation steps (batches) per run")
    ap.add_argument("--final-eval-batches", type=int, default=None,
                    help="batches in the final clean eval (default: the whole arm)")
    ap.add_argument("--test-pi", type=float, default=0.6,
                    help="pi at which the paired tests are run")
    ap.add_argument("--channel", default="ratio",
                    choices=["u_l1", "u_l2", "u_active", "ratio"],
                    help="competence channel the gate filters on")
    ap.add_argument("--tag", default="",
                    help="run identifier appended to the output filenames")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="score the uncontaminated arm every N steps (0 = off)")
    ap.add_argument("--probe-eval-batches", type=int, default=20,
                    help="batches per periodic probe (20 = 1280 images)")
    ap.add_argument("--skip-family", action="store_true", default=False,
                    help="skip the paired tests and their grid check")
    ap.add_argument("--dict", default=None)
    ap.add_argument("--frozen", action="store_true", default=True)
    ap.add_argument("--no-frozen", dest="frozen", action="store_false")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    args = ap.parse_args()
    print(f"backends: {env.configure_backends()}", flush=True)

    tag = SC.label_space_tag(args)
    sev = args.severities[0]
    out = results_root()
    # Resume is keyed on (seed, pi, strategy, corruption), so every other setting that
    # changes results is encoded in the filename suffix.
    suffix = f"q{args.q:g}" if args.mode == "quantile" else f"tau{args.tau_pct:g}"
    if args.mode == "fixed":
        suffix += f"-{args.calib}"
    if args.n_batches != 50:
        suffix += f"-n{args.n_batches}"
    if args.lr != 2.5e-4:
        suffix += f"-lr{args.lr:g}"
    if args.severities[0] != 3:
        suffix += f"-s{args.severities[0]}"
    suffix += f"-{tag}-{args.task_head}-k{args.rank}"   # rank decides the dictionary
    if args.temp != 1.0:
        suffix += f"-t{args.temp:g}"              # temp changes the gate
    if args.calib_corruptions:
        suffix += "-cal" + "".join(c[0] for c in args.calib_corruptions)
    if args.tag:
        suffix += f"-{args.tag}"
    if args.channel != "ratio":
        suffix += f"-{args.channel}"
    raw_path = out / f"stage2_raw-{suffix}.csv"
    traj_path = out / f"stage2_trajectory-{suffix}.csv"

    _, _, fc1000, class_idx = SC.setup(args.tap)
    probe, head_key, y_map = SC.task_head(args, fc1000, class_idx, tag)
    print(f"task head: {head_key} ({probe.out_features}-way)", flush=True)
    art = DictArtifact.load(dicts_root() / f"{args.dict or SC.dict_name('face-lam1', tag, args.rank)}.pt")
    h = R.Harness(probe, art, y_map=y_map)

    # Decode + corrupt every arm once; every run below reads raw bytes.
    from ..cache.images import cache_arm_images
    print("preparing image cache")
    # The `fit` arm feeds Harness.source_prototypes (owttt_gate).
    specs = [ArmSpec("id", None, None, "fit"), ArmSpec("id", None, None, "calib")]
    for c in args.corruptions:
        specs += [ArmSpec("id", c, sev, "calib"),
                  ArmSpec("id", c, sev, "test"),
                  ArmSpec("ood_ninco", c, sev, "test")]
    # --calib-corruptions may name corruptions outside --corruptions; cache their calib arms.
    for c in (args.calib_corruptions or []):
        specs.append(ArmSpec("id", c, sev, "calib"))
    for spec in specs:
        cache_arm_images(spec, verbose=True)

    done = set()
    if args.resume and raw_path.exists():
        prev = pd.read_csv(raw_path)
        done = set(zip(prev.seed, prev.pi, prev.strategy, prev.corruption))
        print(f"resuming: {len(done)} runs already present")
    elif not args.resume:
        raw_path.unlink(missing_ok=True)
        traj_path.unlink(missing_ok=True)

    # Every arm the paired tests use must be in the grid.
    if args.skip_family:
        print("--skip-family: paired tests are not run", flush=True)
    grid = {arm(st, pi) for st in args.strategies for pi in args.pis}
    wanted = {k for c in stage2_family(args.test_pi) for k in (c.a, c.b)
              if isinstance(k, str)}
    if (missing := wanted - grid) and not args.skip_family:
        raise SystemExit(
            f"the paired tests need arms missing from the grid: {sorted(missing)}\n"
            f"  --test-pi {args.test_pi} --pis {args.pis} --strategies {args.strategies}")

    q = args.q if args.mode == "quantile" else None
    total = args.n_seeds * len(args.pis) * len(args.strategies) * len(args.corruptions)
    t0 = time.time()
    n = 0
    # tau depends on (seed, calibration set); under loco the set excludes the deployed
    # corruption. Cached across pi and strategy.
    cal_cache: dict[tuple, dict] = {}

    def thresholds(seed: int, test_corruption: str) -> dict:
        pool = args.calib_corruptions or args.corruptions
        cs = tuple(c for c in pool
                   if not (args.calib == "loco" and c == test_corruption))
        if not cs and args.calib == "loco":
            raise SystemExit(
                f"loco calibration set is empty (pool={list(pool)}, held out "
                f"{test_corruption!r}); pass --calib-corruptions.")
        if (seed, cs) not in cal_cache:
            cal_cache[(seed, cs)] = R.calibrate(h, list(cs), sev, args.tau_pct, seed,
                                                channel=args.channel)
        return cal_cache[(seed, cs)]

    for seed in range(args.n_seeds):
        for corruption in args.corruptions:
            cal = thresholds(seed, corruption)
            for pi in args.pis:
                for strategy in args.strategies:
                    n += 1
                    if (seed, pi, strategy, corruption) in done:
                        continue
                    s, traj = R.run_one(
                        h, strategy, pi, corruption, sev, seed,
                        cal["tau_u"], cal["tau_H"], cal["scale_u"], cal["scale_H"],
                        tau_H_mon=cal["tau_H_mon"], scale_H_mon=cal["scale_H_mon"],
                        eval_every=args.eval_every,
                        probe_eval_batches=args.probe_eval_batches,
                        lr=args.lr, q=q, n_batches=args.n_batches,
                        final_eval_batches=args.final_eval_batches, temp=args.temp,
                        channel=args.channel)
                    s["mode"] = args.mode
                    s["calib"] = args.calib
                    s["calib_corruptions"] = cal["calib_corruptions"]
                    s["task_head"] = args.task_head
                    s["severity"] = sev
                    pd.DataFrame([s]).to_csv(raw_path, mode="a",
                                             header=not raw_path.exists(), index=False)
                    traj.to_csv(traj_path, mode="a",
                                header=not traj_path.exists(), index=False)
                    el = time.time() - t0
                    print(f"  [{n:5d}/{total}] seed {seed:2d} {corruption:15s} pi={pi:<4} "
                          f"{strategy:13s} acc={s['final_acc_id']:.4f} "
                          f"eval={s['final_acc_clean_eval']:.4f} "
                          f"leak={s['ood_leakage']:.3f} rej={s['id_rejection_rate']:.3f} "
                          f"| {el / max(1, n):.1f}s/run eta {(total - n) * el / max(1, n) / 3600:.1f}h",
                          flush=True)
                    env.empty_cache()

    if args.frozen:
        have = set()
        if raw_path.exists():
            prev = pd.read_csv(raw_path)
            have = set(zip(prev.strategy.astype(str), prev.corruption.astype(str)))
        del h
        env.empty_cache()

        # Non-adapting references: "bn_adapt" uses batch-statistic BN with no gradient
        # step (Schneider et al. 2020); "pretrained" uses the stored running statistics.
        # Cells already in the raw file are skipped.
        for name, bn_mode, nb in (("bn_adapt", "affine", args.n_batches),
                                  ("pretrained", "eval", 1)):
            todo = [c for c in args.corruptions if (name, c) not in have]
            if not todo:
                print(f"  {name}: all {len(args.corruptions)} cells present, skipping")
                continue
            hb = R.Harness(probe, art, bn_mode=bn_mode, y_map=y_map)
            for corruption in todo:
                s, _ = R.run_one(hb, "no_gate", 0.0, corruption, sev, 0,
                                 0.0, 0.0, 1.0, 1.0, q=q, n_batches=nb, adapt=False,
                                 final_eval_batches=args.final_eval_batches)
                s.update(strategy=name, mode=args.mode,
                         task_head=args.task_head, severity=sev)
                pd.DataFrame([s]).to_csv(raw_path, mode="a",
                                         header=not raw_path.exists(), index=False)
                print(f"  {name:10s} {corruption:15s} "
                      f"eval={s['final_acc_clean_eval']:.4f}", flush=True)
            del hb
            env.empty_cache()

    raw = pd.read_csv(raw_path)
    raw.to_csv(out / f"stage2_raw-{suffix}-canonical.csv", index=False, float_format="%.6g")

    adapt = raw[~raw.strategy.isin(["bn_adapt", "pretrained"])]
    # Worst cell per (seed, strategy, pi), then aggregate across seeds. A cell-mean
    # table is also written for comparison.
    wc = INF.worst_cell(adapt, {**WORST_ACC, **WORST_LEAK, **WORST_REJ}, by=("seed", "strategy", "pi"))
    wc["monitor"] = [arm(st, p) for st, p in zip(wc.strategy, wc.pi)]

    def _diag(df, keys):
        present = [m for m in ("final_acc_id", "final_acc_clean_eval", "ood_leakage",
                               "id_rejection_rate", "admit_rate") if m in df.columns]
        return (df.groupby(list(keys))
                .agg(**{f"{m}_{s}": (m, s) for m in present for s in ("mean", "std")},
                     n=("seed", "nunique"))
                .reset_index())

    diag = _diag(wc, ("strategy", "pi"))
    diag.insert(0, "mode", args.mode)
    diag.to_csv(out / f"stage2_gate_diagnostics-{suffix}.csv", index=False, float_format="%.6g")
    _diag(adapt, ("mode", "strategy", "pi")).to_csv(
        out / f"stage2_gate_diagnostics_cellmean-{suffix}.csv", index=False, float_format="%.6g")
    print("\n-- gate diagnostics (worst cell per seed, then across seeds) --")
    print(diag.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.skip_family:
        print(f"\nsaved -> {out / f'stage2_raw-{suffix}-canonical.csv'} (family skipped)")
        return 0
    fam = stage2_family(args.test_pi)
    res = INF.run_family(wc, fam)
    # TOST equivalence of the residual and OWTTT gates, margin 0.02.
    piv = wc.pivot_table(index="seed", columns="monitor", values="final_acc_clean_eval")
    key_a, key_b = arm("adaptive_gate", args.test_pi), arm("owttt_gate", args.test_pi)
    if key_a in piv.columns and key_b in piv.columns:
        tost = INF.tost_wilcoxon(piv[key_a] - piv[key_b], delta=0.02)
        res.loc[res.name == RESIDUAL_VS_OWTTT, "p_tost"] = tost["p_tost"]
        res.loc[res.name == RESIDUAL_VS_OWTTT, "tost_equivalent"] = tost["equivalent"]
        print(f"\nResidual vs OWTTT, TOST (delta=0.02): p = {tost['p_tost']:.4g}  "
              f"equivalent = {tost['equivalent']}  median diff = {tost['median_diff']:+.4f}")
    else:
        print(f"\nResidual vs OWTTT TOST skipped: need both {key_a} and {key_b} in the grid")
    res.to_csv(out / f"stage2_hypotheses-{suffix}.csv", index=False, float_format="%.6g")
    print("\nPaired tests across seeds (Wilcoxon signed-rank, Holm-Bonferroni):")
    cols = ["name", "metric", "median_a", "median_diff", "rank_biserial", "p", "p_holm", "reject_h0"]
    # With one seed there are no paired differences and run_family returns an empty frame.
    if res.empty or not set(cols) <= set(res.columns):
        print(f"  (skipped: {raw.seed.nunique()} seed(s), signed-rank needs >= 2)")
    else:
        print(res[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nsaved -> {raw_path}, {out / f'stage2_gate_diagnostics-{suffix}.csv'}, "
          f"{out / f'stage2_hypotheses-{suffix}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
