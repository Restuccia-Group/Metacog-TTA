"""Hypothesis tests over seed-replicated monitor scores.

A seed resamples the per-class fit slice and a subsample of each test arm (the
dictionary optimizer is deterministic). Seeds are paired across monitors, so
comparisons use the Wilcoxon signed-rank test on per-seed differences, with a
paired t-test as a secondary check. Holm-Bonferroni controls the family-wise
error rate within each family of tests. Every p-value is reported with an
effect size (median difference, rank-biserial r).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def wilcoxon(x, y=None, alternative: str = "two-sided") -> dict:
    """Wilcoxon signed-rank test, paired if ``y`` is given, else one-sample vs 0.

    The effect size is the rank-biserial correlation.
    """
    x = np.asarray(x, dtype=float)
    d = x - np.asarray(y, dtype=float) if y is not None else x
    d = d[np.isfinite(d)]
    n_nonzero = int((d != 0).sum())
    if n_nonzero == 0:
        return {
            "test": "wilcoxon",
            "n": int(d.size),
            "n_nonzero": 0,
            "stat": float("nan"),
            "p": 1.0,
            "median_diff": 0.0,
            "rank_biserial": 0.0,
            "note": "all differences exactly zero (deterministic pipeline?)",
        }
    res = stats.wilcoxon(d, alternative=alternative, zero_method="wilcox", correction=True)
    # rank-biserial r = (W+ - W-) / (W+ + W-)
    r = stats.rankdata(np.abs(d[d != 0]))
    wp = float(r[d[d != 0] > 0].sum())
    wm = float(r[d[d != 0] < 0].sum())
    return {
        "test": "wilcoxon",
        "n": int(d.size),
        "n_nonzero": n_nonzero,
        "stat": float(res.statistic),
        "p": float(res.pvalue),
        "median_diff": float(np.median(d)),
        "rank_biserial": (wp - wm) / (wp + wm) if (wp + wm) > 0 else 0.0,
    }


def paired_t(x, y, alternative: str = "two-sided") -> dict:
    """Paired t-test with Cohen's dz."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    d = d[np.isfinite(d)]
    res = stats.ttest_rel(x, y, alternative=alternative, nan_policy="omit")
    sd = d.std(ddof=1)
    return {
        "test": "paired_t",
        "n": int(d.size),
        "stat": float(res.statistic),
        "p": float(res.pvalue),
        "mean_diff": float(d.mean()),
        "cohen_dz": float(d.mean() / sd) if sd > 0 else float("inf"),
    }


def welch_t(x, y, alternative: str = "two-sided") -> dict:
    """Welch's unequal-variance t-test for unpaired contrasts."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    res = stats.ttest_ind(x, y, equal_var=False, alternative=alternative, nan_policy="omit")
    nx, ny = np.isfinite(x).sum(), np.isfinite(y).sum()
    sp = math.sqrt((np.nanvar(x, ddof=1) + np.nanvar(y, ddof=1)) / 2)
    return {
        "test": "welch_t",
        "n_x": int(nx),
        "n_y": int(ny),
        "stat": float(res.statistic),
        "p": float(res.pvalue),
        "mean_diff": float(np.nanmean(x) - np.nanmean(y)),
        "cohen_d": float((np.nanmean(x) - np.nanmean(y)) / sp) if sp > 0 else float("inf"),
    }


def one_sample_vs_threshold(x, threshold: float, alternative: str = "greater") -> dict:
    """Signed-rank test of ``median(x) == threshold``, for threshold criteria."""
    x = np.asarray(x, float)
    out = wilcoxon(x - threshold, alternative=alternative)
    out["threshold"] = threshold
    out["median"] = float(np.median(x[np.isfinite(x)]))
    return out


# --------------------------------------------------------------------------- #
# Multiplicity
# --------------------------------------------------------------------------- #
def holm_bonferroni(pvals, alpha: float = 0.05) -> dict:
    """Holm step-down adjustment; returns adjusted p-values and reject flags.

    Valid under arbitrary dependence (monitors share activations).
    """
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)  # enforce monotonicity
        adj[idx] = min(1.0, running)
    return {"p_adj": adj, "reject": adj < alpha, "alpha": alpha, "m": m}


# --------------------------------------------------------------------------- #
# Pre-registered comparison family
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Comparison:
    name: str
    kind: str  # "paired" | "threshold"
    metric: str  # column in the seed table
    a: str  # monitor A
    b: str | float  # monitor B, or the threshold
    alternative: str
    question: str


def stage1_family(face: str, tag: str, probe: str) -> list[Comparison]:
    """Stage 1 paired tests across seeds.

    The dictionary and prototype comparisons are two-sided; equivalence is tested
    separately with :func:`tost_wilcoxon`.
    """
    d = lambda k: f"{k}-k{face.split('-k')[1].split('-')[0]}-s0-layer4-{tag}"  # noqa: E731
    ent, msp = "entropy|h1000", "msp|h1000"
    ratio = f"{face}|nnls|ratio"
    craft, pca = f"{d('nmf-lam0')}|nnls|ratio", f"{d('pca')}|nnls|ratio"
    return [
        Comparison(
            "Entropy predicts errors better than the residual",
            "paired", "auroc2", ent, ratio, "greater",
            "type-2 AUROC, entropy vs FACE residual",
        ),
        Comparison(
            "Residual separates OOD better than entropy",
            "paired", "auroc_semantic", ratio, ent, "greater",
            "semantic AUROC, FACE residual vs entropy",
        ),
        Comparison(
            "Residual separates OOD better than MSP",
            "paired", "auroc_semantic", ratio, msp, "greater",
            "semantic AUROC, FACE residual vs MSP",
        ),
        Comparison(
            "Fitted dictionary beats random atoms",
            "paired", "auroc_semantic", ratio, f"{d('random')}|nnls|ratio", "greater",
            "semantic AUROC, FACE residual vs random dictionary",
        ),
        Comparison(
            "NMF (CRAFT) vs FACE",
            "paired", "auroc_semantic", craft, ratio, "two-sided",
            "semantic AUROC, NMF residual vs FACE residual",
        ),
        Comparison(
            "PCA vs FACE",
            "paired", "auroc_semantic", pca, ratio, "two-sided",
            "semantic AUROC, PCA residual vs FACE residual",
        ),
        Comparison(
            "OWTTT prototypes vs FACE",
            "paired", "auroc_semantic", "proto|source", ratio, "two-sided",
            "semantic AUROC, OWTTT prototype distance vs FACE residual",
        ),
    ]


def worst_cell(df: pd.DataFrame, directions: dict[str, str],
               by=("seed", "monitor")) -> pd.DataFrame:
    """Collapse cells to the value least favourable to each metric's claim.

    ``directions`` maps metric to "min" or "max". Called per seed before aggregating
    across seeds.
    """
    g = df.groupby(list(by), as_index=False)
    out = None
    for metric, how in directions.items():
        if metric not in df.columns:
            continue
        part = g[metric].min() if how == "min" else g[metric].max()
        out = part if out is None else out.merge(part, on=list(by))
    return out


def tost_wilcoxon(diffs, delta: float) -> dict:
    """Two one-sided signed-rank tests (TOST) for equivalence within +/- ``delta``.

    ``p_tost`` is the larger of the two one-sided p-values.
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    lower = wilcoxon(d - (-delta), alternative="greater")
    upper = wilcoxon(d - delta, alternative="less")
    p = max(lower["p"], upper["p"])
    return {
        "test": "tost_wilcoxon",
        "delta": delta,
        "n": int(d.size),
        "p_lower": lower["p"],
        "p_upper": upper["p"],
        "p_tost": p,
        "equivalent": bool(p < 0.05),
        "median_diff": float(np.median(d)) if d.size else float("nan"),
    }


def run_family(seed_table: pd.DataFrame, family: list[Comparison], alpha: float = 0.05) -> pd.DataFrame:
    """Run every comparison, then Holm-adjust across the family.

    ``seed_table`` is long-form with columns ``seed``, ``monitor`` and the metrics.
    Any remaining rows per (seed, monitor) are averaged, so the unit of analysis is
    the seed.
    """
    # Pivot numeric metric columns only.
    piv = {
        m: seed_table.pivot_table(index="seed", columns="monitor", values=m, aggfunc="mean")
        for m in seed_table.columns
        if m not in ("seed", "monitor", "cell", "corruption", "severity", "ood_domain", "arm")
        and pd.api.types.is_numeric_dtype(seed_table[m])
    }

    rows = []
    for c in family:
        table = piv.get(c.metric)
        if table is None or c.a not in table.columns:
            rows.append({"name": c.name, "p": float("nan"), "note": f"missing metric/monitor: {c.metric}/{c.a}"})
            continue
        x = table[c.a].to_numpy()
        if c.kind == "threshold":
            res = one_sample_vs_threshold(x, float(c.b), alternative=c.alternative)
            res_t = {"p_paired_t": float("nan"), "mean_diff": float("nan")}
            b_label = f"{c.b}"
        else:
            if c.b not in table.columns:
                rows.append({"name": c.name, "p": float("nan"), "note": f"missing monitor: {c.b}"})
                continue
            y = table[c.b].to_numpy()
            res = wilcoxon(x, y, alternative=c.alternative)
            pt = paired_t(x, y, alternative=c.alternative)
            res_t = {"p_paired_t": pt["p"], "mean_diff": pt["mean_diff"], "cohen_dz": pt["cohen_dz"]}
            b_label = c.b
        rows.append(
            {
                "name": c.name,
                "question": c.question,
                "metric": c.metric,
                "a": c.a,
                "b": b_label,
                "alternative": c.alternative,
                "n_seeds": res.get("n"),
                "median_a": float(np.median(x)),
                "median_diff": res.get("median_diff"),
                "rank_biserial": res.get("rank_biserial"),
                "p": res.get("p"),
                **res_t,
                "note": res.get("note", ""),
            }
        )

    df = pd.DataFrame(rows)
    ok = df.p.notna()
    if ok.any():
        h = holm_bonferroni(df.loc[ok, "p"].to_numpy(), alpha=alpha)
        df.loc[ok, "p_holm"] = h["p_adj"]
        df.loc[ok, "reject_h0"] = h["reject"]
    return df
