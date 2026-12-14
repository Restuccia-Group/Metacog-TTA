#!/usr/bin/env python3
"""Reproduce the tables and figures of the paper.

    python reproduce.py tables             # Tables 3, 5, 6, 7 from results/paper (CPU, seconds)
    python reproduce.py figures            # Figures 4 and 5 from results/paper (CPU)
    python reproduce.py setup              # fetch the FACE code into third_party/
    python reproduce.py pipeline           # rerun every experiment (GPU), writes results/
    python reproduce.py tables --results results --check
    python reproduce.py concepts           # Figures 3, 6-10 (needs the pipeline caches)

Run ``python reproduce.py <command> --help`` for options.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from experiments.common.paths import FACE_COMMIT, FACE_REPO, THIRD_PARTY_ROOT  # noqa: E402
from experiments.figures.paper_tables import FILES, LONG  # noqa: E402

PY = sys.executable
COMMON = ["--severities", "3", "--rank", "16"]
TENT = ["--mode", "fixed", "--calib", "loco", "--tau-pct", "90", "--lr", "0.0025"]

# The paper pipeline, in order. Stages resume if interrupted; run them one at a time.
STAGES: dict[str, list[str]] = {
    "download": ["-m", "experiments.scripts.00_download"],
    "probe": ["-m", "experiments.scripts.01_probe_head"],
    "cache": ["-m", "experiments.scripts.02_cache_acts", "--severities", "3",
              "--check-monotonicity"],
    "dicts": ["-m", "experiments.scripts.03_fit_dicts", *COMMON],
    "stage1": ["-m", "experiments.scripts.10_stage1", *COMMON, "--task-head", "h1000",
               "--n-seeds", "15"],
    "grid": ["-m", "experiments.scripts.11_stage2", *COMMON, "--task-head", "h1000",
             "--n-seeds", "15",
             "--strategies", "no_gate", "entropy_gate", "entropy_gate_e0", "entropy_otsu_gate",
             "adaptive_gate", "owttt_gate", "soft_mass_gate", "soft_dual_gate", "oracle",
             *TENT, "--n-batches", "200", "--test-pi", "0.6", "--tag", "grid"],
    "long": ["-m", "experiments.scripts.11_stage2", *COMMON, "--task-head", "h1000",
             "--n-seeds", "10", "--corruptions", "gaussian_noise",
             "--calib-corruptions", "gaussian_noise", "defocus_blur", "fog", "contrast",
             "--pis", "0.0", "0.6",
             "--strategies", "no_gate", "entropy_gate", "entropy_otsu_gate", "adaptive_gate",
             "owttt_gate", "oracle",
             *TENT, "--n-batches", "2000", "--eval-every", "100",
             "--probe-eval-batches", "62", "--skip-family", "--tag", "long"],
}


def run(args: list[str], log: Path | None = None, dry: bool = False) -> None:
    cmd = [PY, *args]
    print("+ " + " ".join(cmd), flush=True)
    if dry:
        return
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"}
    if log is None:
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as p, open(log, "w") as f:
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
    if p.returncode:
        raise SystemExit(f"command failed (exit {p.returncode}), see {log}")


def cmd_setup(a) -> None:
    dest = THIRD_PARTY_ROOT / "FACE"
    if not dest.exists():
        subprocess.run(["git", "clone", "--quiet", FACE_REPO, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", FACE_COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    print(f"FACE at {dest} ({head[:7]})")


def cmd_tables(a) -> None:
    args = ["-m", "experiments.figures.paper_tables", "--results", a.results, "--out", a.out]
    run(args + (["--check"] if a.check else []))


def cmd_figures(a) -> None:
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run(["-m", "experiments.figures.gated_tent_bars", "--data", str(res / FILES["grid"]),
         "--bars", "no_gate", "entropy_otsu_gate", "adaptive_gate", "owttt_gate", "oracle",
         "--ymin", "0.35", "--out-prefix", str(out / "fig4_gated_tent")])
    run(["-m", "experiments.figures.long_horizon", "--data", str(res / FILES["long_traj"]),
         "--baseline-from", str(res / f"stage2_raw-{LONG}-canonical.csv"),
         "--pi", "0.6", "--corruption", "gaussian_noise", "--width", "30",
         "--series", "no_gate", "entropy_otsu_gate", "adaptive_gate", "owttt_gate", "oracle",
         "--out-prefix", str(out / "fig5_long_horizon")])


def cmd_concepts(a) -> None:
    (Path(a.out) / "concepts").mkdir(parents=True, exist_ok=True)
    for corruption in ("clean", "gaussian_noise"):
        run(["-m", "experiments.figures.concept_topk", "--rows", "id", "ood",
             "--corruption", corruption, "--n-samples", "10", "--layout", "short",
             "--out-dir", str(Path(a.out) / "concepts")])


def cmd_pipeline(a) -> None:
    names = list(STAGES)
    todo = a.only or names[names.index(a.start):]
    if not a.dry_run and not (THIRD_PARTY_ROOT / "FACE").exists():
        cmd_setup(a)
    for name in todo:
        print(f"\n=== {name} ===", flush=True)
        run(STAGES[name], log=ROOT / "logs" / f"{name}.log", dry=a.dry_run)
    if not a.only and not a.dry_run:
        cmd_tables(argparse.Namespace(results="results", out="results/tables", check=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup", help="fetch the FACE code (pinned commit) into third_party/")
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser("tables", help="rebuild Tables 3, 5, 6 and 7")
    p.add_argument("--results", default="results/paper",
                   help="directory with the stage CSVs (results/ after a pipeline run)")
    p.add_argument("--out", default="results/tables")
    p.add_argument("--check", action="store_true", help="compare every cell with the paper")
    p.set_defaults(func=cmd_tables)

    p = sub.add_parser("figures", help="draw Figures 4 and 5")
    p.add_argument("--results", default="results/paper")
    p.add_argument("--out", default="figs")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("concepts", help="draw the concept panels (Figures 3, 6-10)")
    p.add_argument("--out", default="figs")
    p.set_defaults(func=cmd_concepts)

    p = sub.add_parser("pipeline", help="run every experiment, then rebuild the tables")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--from", dest="start", choices=list(STAGES), default="download",
                   help="start from this stage")
    g.add_argument("--only", nargs="+", choices=list(STAGES), help="run only these stages")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.set_defaults(func=cmd_pipeline)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
