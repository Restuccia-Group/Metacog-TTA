#!/usr/bin/env python3
"""Paper Figure 5: clean ID accuracy over 2000 adaptation steps, per gating strategy.

Lines are means over seeds with across-seed SD bands; the dashed line is the
unadapted network.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REQUIRED = ["step", "eval_acc", "strategy", "pi", "corruption"]

#: (column key, label, colour, linestyle, marker). Dash patterns keep series
#: distinguishable in greyscale. Use --series to draw a subset.
SERIES = [
    ("no_gate",        "No gate",            "#F34C4C", "--",             "^"),
    ("entropy_gate",   "Entropy (fixed tau)","#D2A679", (0, (3, 1, 1, 1)), "v"),
    ("entropy_otsu_gate", "Entropy",         "#B8860B", (0, (1, 1)),       "X"),
    ("soft_mass_gate", "Competence",         "#719BDB", "-",              "o"),
    ("soft_dual_gate", "Entropy+Competence", "#8e44ad", "-.",             "s"),
    ("owttt_gate",     "OWTTT",              "#20B2AA", (0, (5, 1)),       "P"),
    ("adaptive_gate",  "Concept residual",   "#1C0835", "-",               "*"),
    ("oracle",         "Perfect filter",     "#C9A200", ":",               "D"),
]
#: The unadapted network; a series below it is worse than not adapting.
BASELINE_LABEL = "Unadapted"

# Single-panel figure sizes.
#: ``AXIS`` and ``LEG`` print at the same size as in ``gated_tent_bars`` (7.4pt and
#: 6.7pt at a 3.3in column). The constants differ because this panel saves narrower.
FONT, AXIS, LEG, AXLW = 45, 67, 61, 2.6
LW, MS, MEW, GRIDLW = 5.0, 18.0, 1.8, 1.2
TICK_W, TICK_L, TICK_PAD, LABELPAD = 1.8, 8.0, 8.0, 10.0
#: Printed text size is font_pt * print_width_in / fig_width_in; --font-scale changes
#: font_pt and leaves figsize alone.


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="stage2_trajectory-*.csv with eval_acc")
    ap.add_argument("--baseline", type=float, default=None,
                    help="unadapted accuracy on this cell, drawn as the reference line "
                         "(--baseline-from reads it from the raw table instead)")
    ap.add_argument("--baseline-from", default=None,
                    help="stage2_raw-*.csv to read the baseline from: mean "
                         "final_acc_clean_eval of the --baseline-strategy rows for "
                         "--corruption")
    ap.add_argument("--baseline-strategy", default="pretrained",
                    help="strategy row used as the baseline (default: the frozen "
                         "pretrained network)")
    ap.add_argument("--pi", type=float, default=None, help="filter to one contamination rate")
    ap.add_argument("--corruption", default=None)
    ap.add_argument("--series", nargs="+", default=None,
                    help="strategy keys to draw, in legend order. Default: every key "
                         "in SERIES present in the data.")
    ap.add_argument("--width", type=float, default=24.0,
                    help="figure width in inches; height scales with it")
    ap.add_argument("--markevery", type=int, default=2,
                    help="markers every N probes; dense markers smear into a band")
    ap.add_argument("--out-prefix", default="figs/long_horizon")
    ap.add_argument("--ylim", nargs=2, type=float, default=None,
                    metavar=("LO", "HI"),
                    help="y range. Default: fit the drawn series, their SD bands and the "
                         "baseline; pass 0 1 for the full accuracy range.")
    ap.add_argument("--print-width", type=float, default=3.3,
                    help="printed figure width in inches (single column 3.3, double 7.0); "
                         "used only to report printed text size")
    ap.add_argument("--use-tex", action="store_true", default=False)
    ap.add_argument("--font-scale", type=float, default=1.0)
    return ap.parse_args()


def load_df(path: Path, pi, corruption) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path.resolve()}\nExpected columns: {REQUIRED}")
    df = pd.read_csv(path)
    if missing := set(REQUIRED) - set(df.columns):
        raise ValueError(
            f"{path.resolve()} is missing columns: {sorted(missing)}.  'eval_acc' comes "
            f"from running the driver with --eval-every N.")
    df["strategy"] = df["strategy"].astype(str)
    for c in ("step", "eval_acc", "pi"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["step", "eval_acc"])
    if pi is not None:
        df = df[np.isclose(df.pi, pi)]
    if corruption is not None:
        df = df[df.corruption.astype(str) == corruption]
    if df.empty:
        raise ValueError(f"no rows with eval_acc for pi={pi} corruption={corruption}")
    return df


def resolve_baseline(args) -> float:
    """The unadapted reference: from --baseline-from if given, else --baseline."""
    if args.baseline_from is None:
        if args.baseline is None:
            raise SystemExit("pass --baseline-from <stage2_raw-*.csv> (preferred) or --baseline <float>")
        return args.baseline
    p = Path(args.baseline_from)
    if not p.exists():
        raise FileNotFoundError(f"--baseline-from not found: {p.resolve()}")
    raw = pd.read_csv(p)
    sel = raw[raw.strategy.astype(str) == args.baseline_strategy]
    if args.corruption is not None:
        sel = sel[sel.corruption.astype(str) == args.corruption]
    if sel.empty:
        raise ValueError(
            f"no {args.baseline_strategy!r} row for corruption={args.corruption} in {p.name}; "
            f"have {sorted(set(raw.strategy.astype(str)))}")
    vals = pd.to_numeric(sel.final_acc_clean_eval, errors="coerce").dropna()
    v = float(vals.mean())
    print(f"baseline: {args.baseline_strategy} on {args.corruption} = {v:.6f} "
          f"(mean of {len(vals)} row(s) from {p.name})")
    if args.baseline is not None and abs(args.baseline - v) > 1e-6:
        print(f"  NOTE: --baseline {args.baseline:.6f} given as well; using the file's value")
    return v


def report_printed_size(fig, print_width_in: float, sizes: dict) -> None:
    """Print each font class's size once the figure is scaled to ``print_width_in``.

    Printed pt = figure pt * print_width / saved_width, with the saved width taken from
    the tight bbox after layout.
    """
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    scale = print_width_in / bb.width
    got = ", ".join(f"{k} {v * scale:.1f}pt" for k, v in sizes.items())
    print(f"printed at {print_width_in:g}in wide ({bb.width:.1f}in saved): {got}")


def setup_style(use_tex: bool, fs: float) -> dict:
    mpl.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
    mpl.rcParams["text.usetex"] = use_tex
    mpl.rcParams["text.latex.preamble"] = (
        r"\usepackage{newtxmath}\renewcommand{\rmdefault}{ptm}\fontseries{m}\selectfont")
    mpl.rcParams["font.size"] = FONT * fs
    mpl.rcParams["axes.linewidth"] = AXLW * fs
    # Embed TrueType (no Type 3 fonts).
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    return {"axis": AXIS * fs, "leg": LEG * fs, "lw": LW * fs, "ms": MS * fs,
            "mew": MEW * fs, "grid": GRIDLW * fs, "tw": TICK_W * fs,
            "tl": TICK_L * fs, "tp": TICK_PAD * fs, "lp": LABELPAD * fs}


def main() -> None:
    args = parse_args()
    S = setup_style(args.use_tex, args.font_scale)
    df = load_df(Path(args.data), args.pi, args.corruption)
    baseline = resolve_baseline(args)

    series = SERIES
    if args.series:
        known = {k for k, *_ in SERIES}
        if bad := [k for k in args.series if k not in known]:
            raise ValueError(f"unknown series {bad}; known keys: {sorted(known)}")
        order = {k: i for i, k in enumerate(args.series)}
        series = sorted((s for s in SERIES if s[0] in order), key=lambda s: order[s[0]])

    fig, ax = plt.subplots(figsize=(args.width, 18.0 * args.width / 24.0))
    # The driver records the 0-indexed step of each probe; plot completed updates.
    df = df.assign(step=df["step"] + 1)
    piv = df.pivot_table(index="step", columns="strategy", values="eval_acc",
                         aggfunc="mean")
    # Across-seed SD, drawn as a band (none at one seed).
    sd = df.pivot_table(index="step", columns="strategy", values="eval_acc",
                        aggfunc=lambda v: np.std(v, ddof=1) if len(v) > 1 else np.nan)
    n_seeds = int(df.seed.nunique()) if "seed" in df.columns else 1

    for key, label, colour, ls, marker in series:
        if key not in piv.columns:
            continue
        s = piv[key].dropna()
        if key in sd.columns:
            e = sd[key].reindex(s.index)
            if e.notna().any():
                ax.fill_between(s.index.values, (s - e).values, (s + e).values,
                                color=colour, alpha=0.18, linewidth=0, zorder=2)
        ax.plot(s.index.values, s.values, color=colour, linestyle=ls, marker=marker,
                markersize=S["ms"], markeredgecolor="black", markeredgewidth=S["mew"],
                linewidth=S["lw"], label=label, markevery=args.markevery, zorder=3)

    ax.axhline(baseline, color="black", linestyle=(0, (6, 2)),
               linewidth=S["lw"] * 1.1, zorder=4, label=BASELINE_LABEL)

    ax.set_xlabel("Adaptation step", fontsize=S["axis"], labelpad=S["lp"])
    ax.set_ylabel("ID accuracy", fontsize=S["axis"], labelpad=S["lp"])
    steps = np.sort(piv.index.values)
    ax.set_xticks(np.arange(0, steps.max() + 1, 400))
    # y range from the drawn series only.
    drawn = piv[[k for k, *_ in series if k in piv.columns]]
    # pivot_table drops all-NaN columns; reindex so a missing SD counts as zero.
    dsd = sd.reindex(index=drawn.index, columns=drawn.columns).fillna(0.0)
    if args.ylim:
        lo, hi = sorted(args.ylim)
    else:
        lo = 0.1 * np.floor(min((drawn - dsd).min().min(), baseline) / 0.1 - 1e-9)
        hi = 0.1 * np.ceil(max((drawn + dsd).max().max(), baseline) / 0.1 + 1e-9)
    ax.set_yticks(np.arange(lo, hi + 0.05, 0.1))
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, steps.max())
    ax.grid(True, linestyle="--", linewidth=S["grid"], alpha=0.45, zorder=0)
    ax.tick_params(axis="both", which="both", labelsize=S["axis"], width=S["tw"],
                   length=S["tl"], pad=S["tp"])
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    handles, labels = ax.get_legend_handles_labels()

    def place(ncol_):
        # Bold legend, matching gated_tent_bars.
        lg = fig.legend(handles, labels, loc="lower center", ncol=ncol_,
                        prop={"weight": "bold", "size": S["leg"]},
                        frameon=True, fancybox=False,
                        framealpha=1.0, facecolor="white", edgecolor="gray",
                        handlelength=2.8, handletextpad=0.9, columnspacing=1.4,
                        labelspacing=0.6, borderpad=0.7)
        lg.get_frame().set_linewidth(2.8)
        fig.canvas.draw()
        return lg, lg.get_window_extent().width / fig.dpi

    plt.tight_layout(pad=0.4)
    # Use the fewest legend rows that fit the figure width.
    leg = None
    for rows in range(1, len(labels) + 1):
        cand, w_in = place(int(np.ceil(len(labels) / rows)))
        if leg is not None:
            leg.remove()
        leg = cand
        if w_in <= fig.get_size_inches()[0]:
            break
    w_in = leg.get_window_extent().width / fig.dpi
    assert w_in <= fig.get_size_inches()[0] + 0.5, \
        f"legend {w_in:.1f}in > figure {fig.get_size_inches()[0]:.1f}in even at one " \
        f"label per row; shorten the labels or raise --width"
    # Centre the legend on the axes, since the y labels widen the left margin.
    fbb, abb = fig.get_window_extent(), ax.get_window_extent()
    leg.set_bbox_to_anchor(((abb.x0 + abb.x1) / 2 / fbb.width, abb.y1 / fbb.height),
                           transform=fig.transFigure)

    plt.savefig(f"{args.out_prefix}.pdf", bbox_inches="tight", bbox_extra_artists=(leg,))
    plt.savefig(f"{args.out_prefix}.png", dpi=300, bbox_inches="tight",
                bbox_extra_artists=(leg,))
    print(f"[OK] Saved: {args.out_prefix}.pdf and {args.out_prefix}.png")
    report_printed_size(fig, args.print_width,
                        {"ticks/axis": S["axis"], "legend": S["leg"]})

    print(f"\n{n_seeds} seed(s); bands are the across-seed SD"
          + (" (not drawn at one seed)" if n_seeds < 2 else ""))
    print(f"unadapted = {baseline:.4f}")
    for key, label, *_ in series:
        if key in piv.columns:
            s = piv[key].dropna()
            crossed = s.index[s.values < baseline]
            when = f"step {int(crossed[0])}" if len(crossed) else "never"
            print(f"  {label:20s} peak {s.max():.3f} @ {int(s.idxmax()):5d}  "
                  f"final {s.iloc[-1]:.3f}  falls below unadapted: {when}")


if __name__ == "__main__":
    main()
