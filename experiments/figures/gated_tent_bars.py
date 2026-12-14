#!/usr/bin/env python3
"""Paper Figure 4: ID accuracy after 200 Tent steps vs OOD contamination rate pi, per gate.

One panel per corruption; bars are gating strategies, error bars the across-seed SD,
and the dashed line is the unadapted network.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REQUIRED = ["strategy", "corruption", "pi", "final_acc_clean_eval", "seed"]

#: Bars in plot order: (key, label, facecolor). Colours match ``long_horizon.SERIES``.
#: ``oracle`` admits exactly the ID samples. ``soft_mass_gate``/``soft_dual_gate`` use
#: the concept cue with a fixed calibrated tau (threshold ablation).
BARS = [
    ("no_gate",           "No gate",              "tomato"),
    ("entropy_gate",      "Entropy (fixed tau)",  "burlywood"),
    ("entropy_otsu_gate", "Entropy",              "#A9752F"),
    ("adaptive_gate",     "Concept residual",     "#1C0835"),
    ("owttt_gate",        "OWTTT",                "#20B2AA"),
    ("oracle",            "Perfect filter",       "gold"),
    ("soft_mass_gate",    "Competence (fixed)",   "#719BDB"),
    ("soft_dual_gate",    "Entropy+Competence",   "#8e44ad"),
]
#: Unadapted network (BN on stored running statistics), drawn as a horizontal line.
BASELINE = ("pretrained", "Unadapted", "black")

CELLS = ["gaussian_noise", "defocus_blur", "fog", "contrast"]
CELL_LABEL = {"gaussian_noise": "Gaussian noise", "defocus_blur": "Defocus blur",
              "fog": "Fog", "contrast": "Contrast"}

# 2x2 grid anchor.
FONT, AXIS, LEG, AXLW = 90, 110, 100, 3.4
BAR_EDGE, MEW = 2.0, 3.0
#: Title padding, so bottom-row titles clear the top spine.
TITLE_PAD = 24.0
#: Baseline line width; it is drawn over the bars.
REF_LW = 8.0
TICK_W, TICK_L, TICK_PAD, LABELPAD = 2.8, 12.0, 10.0, 14.0
GROUP_STRIDE = 1.45
#: Printed text size is font_pt * print_width_in / fig_width_in; --font-scale changes
#: font_pt and leaves figsize alone.


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="stage2_raw-*.csv")
    ap.add_argument("--agg", default="mean", choices=["mean", "median"])
    ap.add_argument("--cells", nargs="+", default=None)
    ap.add_argument("--bars", nargs="+", default=None,
                    help="strategy keys to draw, in plot order. Default: every key in "
                         "BARS present in the data.")
    ap.add_argument("--out-prefix", default="figs/gated_tent_bars")
    ap.add_argument("--ymax", type=float, default=1.0)
    ap.add_argument("--ymin", type=float, default=0.0,
                    help="y-axis floor. Values above 0 truncate the bars; the script "
                         "exits if any drawn value (bar minus SD, or the unadapted "
                         "line) falls below it.")
    ap.add_argument("--print-width", type=float, default=3.3,
                    help="printed figure width in inches (single column 3.3, double 7.0); "
                         "used only to report printed text size")
    ap.add_argument("--use-tex", action="store_true", default=False)
    ap.add_argument("--font-scale", type=float, default=1.0)
    return ap.parse_args()


def load_df(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path.resolve()}\nExpected columns: {REQUIRED}")
    df = pd.read_csv(path)
    if missing := set(REQUIRED) - set(df.columns):
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    df["strategy"] = df.strategy.astype(str)
    df["corruption"] = df.corruption.astype(str)
    for c in ("pi", "final_acc_clean_eval"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["pi", "final_acc_clean_eval"])


def setup_style(use_tex: bool, fs: float) -> None:
    mpl.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
    mpl.rcParams["text.usetex"] = use_tex
    mpl.rcParams["text.latex.preamble"] = (
        r"\usepackage{newtxmath}\renewcommand{\rmdefault}{ptm}\fontseries{m}\selectfont")
    mpl.rcParams["font.size"] = FONT * fs
    mpl.rcParams["axes.linewidth"] = AXLW * fs
    # Embed TrueType (no Type 3 fonts).
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42


def report_printed_size(fig, print_width_in: float, sizes: dict) -> None:
    """Print each font class's size once the figure is scaled to ``print_width_in``.

    Printed pt = figure pt * print_width / saved_width, with the saved width taken from
    the tight bbox after layout.
    """
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    scale = print_width_in / bb.width
    got = ", ".join(f"{k} {v * scale:.1f}pt" for k, v in sizes.items())
    print(f"printed at {print_width_in:g}in wide ({bb.width:.1f}in saved): {got}")


def main() -> None:
    args = parse_args()
    fs = args.font_scale
    setup_style(args.use_tex, fs)
    df = load_df(Path(args.data))

    cells = [c for c in (args.cells or CELLS) if c in set(df.corruption)]
    if not cells:
        raise ValueError(f"no requested cell present; have {sorted(set(df.corruption))}")
    bars = [b for b in BARS if b[0] in set(df.strategy)]
    if args.bars:
        known = {b[0] for b in BARS}
        if bad := [k for k in args.bars if k not in known]:
            raise ValueError(f"unknown bar {bad}; known keys: {sorted(known)}")
        order = {k: i for i, k in enumerate(args.bars)}
        bars = sorted((b for b in bars if b[0] in order), key=lambda b: order[b[0]])
    if not bars:
        raise ValueError(f"no plottable strategy; have {sorted(set(df.strategy))}")
    # With a raised floor, exit if any drawn value would be clipped.
    if args.ymin > 0:
        drawn = df[df.strategy.isin([b[0] for b in bars] + [BASELINE[0]])]
        gg = drawn.groupby(["corruption", "strategy", "pi"]).final_acc_clean_eval
        floor = float((gg.mean() - gg.std(ddof=1).fillna(0.0)).min())
        if floor < args.ymin:
            raise SystemExit(
                f"--ymin {args.ymin:g} would clip: the lowest drawn value (bar minus its "
                f"across-seed SD, or the unadapted line) is {floor:.4f}.  Lower --ymin.")
    # Report strategies in the data that are not drawn.
    if extra := set(df.strategy) - {b[0] for b in bars} - {BASELINE[0], "bn_adapt"}:
        print(f"NOT PLOTTED (present in data, not drawn): {sorted(extra)}")

    if args.ymin > 0:
        print(f"NOTE: y axis truncated at {args.ymin:g}; bar lengths are no longer "
              f"proportional to accuracy.  Declare it in the caption.")
    agg = args.agg
    base = (df[df.strategy == BASELINE[0]]
            .groupby("corruption").final_acc_clean_eval.agg(agg))
    grid = df[df.strategy.isin([b[0] for b in bars])]
    pis = np.sort(grid.pi.unique())
    g = grid.groupby(["corruption", "strategy", "pi"]).final_acc_clean_eval
    val = g.agg(agg)
    # Across-seed SD; ddof=1 gives NaN for a single seed, drawn as no error bar.
    err = g.std(ddof=1)
    n_seeds = int(grid.seed.nunique())

    width = 0.8 * GROUP_STRIDE / len(bars)
    offs = (np.arange(len(bars)) - (len(bars) - 1) / 2.0) * width
    centres = np.arange(len(pis)) * GROUP_STRIDE

    nrow, ncol = (1, 1) if len(cells) == 1 else (2, 2)
    fig, axes = plt.subplots(nrow, ncol, figsize=(48, 36),
                             sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor("white")

    for axi, cell in zip(axes.ravel(), cells):
        axi.set_facecolor("white")
        for (strat, _, colour), off in zip(bars, offs):
            h = [val.get((cell, strat, p), np.nan) for p in pis]
            e = [err.get((cell, strat, p), np.nan) for p in pis]
            axi.bar(centres + off, h, width=width, facecolor=colour,
                    edgecolor="black", linewidth=BAR_EDGE * fs, zorder=3,
                    yerr=None if np.all(np.isnan(e)) else e,
                    error_kw=dict(ecolor="black", elinewidth=BAR_EDGE * fs * 1.2,
                                  capsize=10 * fs, capthick=BAR_EDGE * fs * 1.2,
                                  zorder=5))
        if cell in base.index:
            axi.axhline(base[cell], linestyle=(0, (5, 2.5)), linewidth=REF_LW * fs,
                        color=BASELINE[2], zorder=6, solid_capstyle="butt")
        axi.set_title(CELL_LABEL[cell], fontsize=AXIS * fs, weight="bold",
                      pad=TITLE_PAD * fs)
        axi.set_xticks(centres)
        axi.set_xticklabels([f"{p:g}" for p in pis])
        axi.set_xlim(centres[0] - GROUP_STRIDE * 0.6, centres[-1] + GROUP_STRIDE * 0.6)
        axi.set_ylim(args.ymin, args.ymax)
        step = 0.2 if (args.ymax - args.ymin) > 0.7 else 0.1
        first = np.ceil(args.ymin / step - 1e-9) * step
        yt = np.arange(first, args.ymax + 1e-9, step)
        axi.set_yticks(yt)
        axi.set_yticklabels([f"{v:.1f}" for v in yt])
        axi.tick_params(axis="both", which="both", labelsize=AXIS * fs,
                        width=TICK_W * fs, length=TICK_L * fs, pad=TICK_PAD * fs)
        axi.grid(True, axis="y", which="major", linewidth=0.5 * fs, color="gray",
                 zorder=0)
        axi.minorticks_on()
        axi.grid(True, axis="y", which="minor", linewidth=0.05 * fs,
                 color="lightgray", zorder=0)
        axi.tick_params(axis="x", which="minor", bottom=False)

    handles = [Patch(facecolor=c, edgecolor="black", linewidth=1.6 * fs,
                     label=lab) for _, lab, c in bars]
    handles.append(Line2D([], [], color=BASELINE[2], linestyle=(0, (5, 2.5)),
                          linewidth=REF_LW * fs, label=BASELINE[1]))
    labels = [h.get_label() for h in handles]

    def make_legend(ncol_):
        lg = fig.legend(handles, labels, loc="lower center", ncol=ncol_,
                        prop={"weight": "bold", "size": LEG * fs},
                        frameon=True, fancybox=False, framealpha=1.0,
                        facecolor="white", edgecolor="gray", handlelength=2.8,
                        handletextpad=0.9, columnspacing=1.4, labelspacing=0.6,
                        borderpad=0.7)
        lg.get_frame().set_linewidth(2.8 * fs)
        fig.canvas.draw()
        return lg, lg.get_window_extent().width / fig.dpi

    leg, w_in = make_legend(len(labels))
    if w_in > fig.get_size_inches()[0]:
        leg.remove()
        leg, w_in = make_legend(int(np.ceil(len(labels) / 2)))
        print(f"     legend wrapped to 2 rows ({w_in:.1f}in)")
    assert w_in <= fig.get_size_inches()[0], f"legend {w_in:.1f}in overflows"

    XLAB = r"OOD contamination rate, $\pi$"
    YLAB = r"ID Accuracy"
    plt.tight_layout(pad=0.4)
    if nrow > 1:
        plt.subplots_adjust(wspace=0.14, hspace=0.34)
        # Hide the bottom-left 0.0 label at the axis corner; keep it when the axis is
        # truncated, since it then shows the floor value.
        if args.ymin <= 0:
            axes[1, 0].get_yticklabels()[0].set_visible(False)
    fig.canvas.draw()
    W, H = fig.get_window_extent().width, fig.get_window_extent().height
    pad = 0.010
    bot = min(a.get_tightbbox().y0 for a in axes[-1, :]) / H - pad
    lef = min(a.get_tightbbox().x0 for a in axes[:, 0]) / W - pad
    sx = fig.supxlabel(XLAB, fontsize=AXIS * fs, y=bot, va="top")
    sy = fig.supylabel(YLAB, fontsize=AXIS * fs, x=lef, ha="right")
    fig.canvas.draw()
    top = max(max(a.get_window_extent().y1, a.title.get_window_extent().y1)
              for a in axes.ravel())
    leg.set_bbox_to_anchor((0.5, top / fig.get_window_extent().height),
                           transform=fig.transFigure)
    fig.canvas.draw()
    print(f"     legend {leg.get_window_extent().width / fig.dpi:.1f}in / "
          f"figure {fig.get_size_inches()[0]:.1f}in")

    extra = (leg, sx, sy)
    plt.savefig(f"{args.out_prefix}.pdf", bbox_inches="tight", bbox_extra_artists=extra)
    plt.savefig(f"{args.out_prefix}.png", dpi=300, bbox_inches="tight",
                bbox_extra_artists=extra)
    print(f"[OK] Saved: {args.out_prefix}.pdf and {args.out_prefix}.png")
    report_printed_size(fig, args.print_width,
                        {"ticks/titles": AXIS * fs, "legend": LEG * fs})
    print(f"{n_seeds} seed(s); error bars are the across-seed SD"
          + (" (not drawn at one seed)" if n_seeds < 2 else ""))
    print(f"     unadapted: {base.round(3).to_dict()}")
    print(val.unstack("pi").round(3).to_string())


if __name__ == "__main__":
    main()
