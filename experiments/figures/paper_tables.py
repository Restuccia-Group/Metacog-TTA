"""Tables 3, 5, 6 and 7 of the paper, rebuilt from the stage CSVs.

    python -m experiments.figures.paper_tables --results results/paper --check

Prints the tables and writes one CSV per table, plus all of them as text in
``tables.txt``, to ``--out``.
With ``--check`` every cell is compared with the value printed in the paper
(``paper_values.json``) at the paper's precision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

GRID = "tau90-loco-n200-lr0.0025-y10-h1000-k16-grid"
LONG = "tau90-loco-n2000-lr0.0025-y10-h1000-k16-calgdfc-long"
FILES = {
    "stage1": "stage1_summary-y10-h1000-s3-k16.csv",
    "grid": f"stage2_raw-{GRID}-canonical.csv",
    "long_traj": f"stage2_trajectory-{LONG}.csv",
}

CORRUPTIONS = {"gaussian_noise": "Gaussian noise", "defocus_blur": "Defocus blur",
               "fog": "Fog", "contrast": "Contrast"}
PIS = [0.0, 0.2, 0.4, 0.6, 0.8]

# Paper row label -> Stage 2 strategy name.
GATES = {
    "No gate": "no_gate",
    "Entropy": "entropy_otsu_gate",
    "Residual (ours)": "adaptive_gate",
    "OWTTT": "owttt_gate",
    "Perfect filter": "oracle",
}

# Paper row label -> Stage 1 monitor name (prefix before the dictionary seed/tap suffix).
MONITORS = {
    "Entropy": "entropy|h1000",
    "MSP": "msp|h1000",
    "OWTTT": "proto|source",
    "FACE": "face-lam1-k16-",
    "CRAFT": "nmf-lam0-k16-",
    "PCA": "pca-k16-",
}
METRICS3 = [("auroc_semantic", "AUROC_sem"), ("auroc_corruption", "AUROC_corr"),
            ("auroc2", "AUROC_2")]


def fmt(mean: float, sd: float, digits: int = 3, lead: bool = False) -> str:
    s = f"{sd:.{digits}f}"
    return f"{mean:.{digits}f}±{s if lead else s.lstrip('0')}"


class Checker:
    """Compares rebuilt values with the paper at the printed number of decimals."""

    def __init__(self, path: Path):
        self.paper = json.loads(path.read_text())
        self.rows: list[dict] = []

    def add(self, table: str, cell: str, ours: float, paper: float, digits: int) -> None:
        ok = abs(ours - paper) <= 0.5 * 10 ** -digits + 1e-9
        self.rows.append({"table": table, "cell": cell, "ours": ours, "paper": paper, "ok": ok})

    def pair(self, table, cell, ours_mean, ours_sd, paper_pair, digits=3):
        self.add(table, cell + " mean", ours_mean, paper_pair[0], digits)
        self.add(table, cell + " sd", ours_sd, paper_pair[1], digits)

    def report(self) -> bool:
        df = pd.DataFrame(self.rows)
        print("\nComparison with the paper (rounded to the printed precision):")
        for t, g in df.groupby("table", sort=False):
            dev = (g.ours - g.paper).abs().max()
            print(f"  {t}: {int(g.ok.sum())}/{len(g)} cells match, max |diff| {dev:.4f}")
        for r in df[~df.ok].itertuples():
            print(f"    mismatch {r.table} {r.cell}: ours {r.ours:.4f}, paper {r.paper}")
        return bool(df.ok.all())


def table3(stage1: pd.DataFrame, chk: Checker | None) -> pd.DataFrame:
    rows = []
    for label, key in MONITORS.items():
        hit = stage1[stage1.monitor.str.startswith(key)]
        if key.endswith("-"):
            hit = hit[hit.monitor.str.endswith("|nnls|ratio")]
        if len(hit) != 1:
            raise ValueError(f"expected one Stage 1 row for {label}, found {len(hit)}")
        r = hit.iloc[0]
        row = {"Monitor": label}
        for i, (col, name) in enumerate(METRICS3):
            m, s = r[f"{col}_mean"], r[f"{col}_std"]
            row[name] = fmt(m, s)
            if chk:
                chk.pair("Table 3", f"{label} {name}", m, s, chk.paper["t3"][label][i])
        rows.append(row)
    return pd.DataFrame(rows)


def table5(traj: pd.DataFrame, chk: Checker | None) -> pd.DataFrame:
    t = traj[(traj.pi == 0.6) & (traj.corruption == "gaussian_noise")].dropna(subset=["eval_acc"])
    t = t.assign(step=t.step + 1)
    rows = []
    for step in range(200, 2001, 200):
        row = {"Step": step}
        at = t[t.step == step]
        for i, (label, strat) in enumerate(GATES.items()):
            v = at[at.strategy == strat].eval_acc
            row[label] = fmt(v.mean(), v.std())
            if chk:
                chk.pair("Table 5", f"step {step} {label}", v.mean(), v.std(),
                         chk.paper["t5"][str(step)][i])
        rows.append(row)
    return pd.DataFrame(rows)


def table6(grid: pd.DataFrame, chk: Checker | None) -> pd.DataFrame:
    rows = []
    for corr, cname in CORRUPTIONS.items():
        g = grid[grid.corruption == corr]
        for label, strat in GATES.items():
            row = {"Corruption": cname, "Protocol": label}
            for j, pi in enumerate(PIS):
                v = g[(g.strategy == strat) & (g.pi == pi)].final_acc_clean_eval
                row[f"pi={pi}"] = fmt(v.mean(), v.std())
                if chk:
                    chk.pair("Table 6", f"{corr} {label} pi={pi}", v.mean(), v.std(),
                             chk.paper["t6"][corr][label][j])
            rows.append(row)
        base = g[g.strategy == "pretrained"].final_acc_clean_eval.mean()
        rows.append({"Corruption": cname, "Protocol": "Unadapted",
                     **{f"pi={pi}": "" for pi in PIS}, "pi=0.4": f"{base:.3f}"})
        if chk:
            chk.add("Table 6", f"{corr} Unadapted", base, chk.paper["t6"][corr]["Unadapted"], 3)
    return pd.DataFrame(rows)


def admitted_ood(grid: pd.DataFrame) -> pd.DataFrame:
    """Per seed: fraction of OOD samples admitted by the entropy and residual gates."""
    g = grid[grid.pi > 0].set_index(["corruption", "pi", "seed", "strategy"]).ood_leakage
    w = g.unstack("strategy")[["entropy_otsu_gate", "adaptive_gate"]]
    return w.assign(ratio=w.entropy_otsu_gate / w.adaptive_gate)


def table7(grid: pd.DataFrame, chk: Checker | None) -> pd.DataFrame:
    w = admitted_ood(grid)
    rows = []
    for corr, cname in CORRUPTIONS.items():
        row = {"Corruption": cname}
        for j, pi in enumerate(PIS[1:]):
            c = w.loc[(corr, pi)]
            cols = [("Entropy", c.entropy_otsu_gate, 3), ("Residual", c.adaptive_gate, 3),
                    ("Ratio", c.ratio, 1)]
            for k, (name, v, d) in enumerate(cols):
                text = fmt(v.mean(), v.std(), d, lead=True)
                row[f"pi={pi} {name}"] = text + (" x" if name == "Ratio" else "")
                if chk:
                    chk.pair("Table 7", f"{corr} pi={pi} {name}", v.mean(), v.std(),
                             chk.paper["t7"][corr][j][k], d)
        rows.append(row)
    return pd.DataFrame(rows)


def headline(grid: pd.DataFrame, traj: pd.DataFrame) -> list[str]:
    """The two numbers quoted in the abstract."""
    w = admitted_ood(grid).groupby(["corruption", "pi"]).ratio.mean()
    (corr, pi), best = w.idxmax(), w.max()
    t = traj[(traj.pi == 0.6) & (traj.corruption == "gaussian_noise") & (traj.step == 1999)]
    acc = t.groupby("strategy").eval_acc.mean()
    ent, res, ora = acc["entropy_otsu_gate"], acc["adaptive_gate"], acc["oracle"]
    return [
        f"Largest reduction in admitted OOD samples, entropy gate / residual gate: "
        f"{best:.1f}x ({corr}, pi={pi:g})",
        f"Share of the entropy-to-perfect-filter gap recovered by the residual gate after "
        f"2000 steps (Gaussian noise, pi=0.6): {100 * (res - ent) / (ora - ent):.1f}%",
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/paper", help="directory with the stage CSVs")
    ap.add_argument("--out", default="results/tables", help="where to write the tables")
    ap.add_argument("--check", action="store_true", help="compare with the paper's numbers")
    args = ap.parse_args()

    src = Path(args.results)
    missing = [f for f in FILES.values() if not (src / f).exists()]
    if missing:
        raise FileNotFoundError(f"missing in {src}: {', '.join(missing)}")
    stage1 = pd.read_csv(src / FILES["stage1"])
    grid = pd.read_csv(src / FILES["grid"])
    traj = pd.read_csv(src / FILES["long_traj"])

    chk = Checker(Path(__file__).with_name("paper_values.json")) if args.check else None
    tables = {
        "table3": ("Table 3: metacognitive cue evaluation, mean ± SD over 15 seeds",
                   table3(stage1, chk)),
        "table5": ("Table 5: clean ID accuracy vs adaptation step, Gaussian noise, pi=0.6, "
                   "10 seeds", table5(traj, chk)),
        "table6": ("Table 6: clean ID accuracy after 200 adaptation steps, 15 seeds",
                   table6(grid, chk)),
        "table7": ("Table 7: fraction of OOD samples admitted for adaptation, 15 seeds",
                   table7(grid, chk)),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    text = []
    for name, (title, df) in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        text.append(f"{title}\n\n{df.to_string(index=False)}\n")
    text.append("\n".join(headline(grid, traj)) + "\n")
    (out / "tables.txt").write_text("\n\n".join(text), encoding="utf-8")
    print("\n\n".join(text))
    print(f"written to {out}/")

    if chk:
        return 0 if chk.report() else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
