#!/usr/bin/env python3
"""Concept panels (paper Figures 3, 6-10): a test image and its top-k source concepts.

A test feature ``z`` is coded as ``u >= 0`` against the frozen dictionary ``V_s``,
with residual ``m(z) = ||z - u V_s|| / ||z||``. Each atom is shown by its
top-activating crops in the fit set, found by coding the spatial tokens of the
layer4 map against ``V_s`` (tokens share the 512-d channel space of the GAP
features). The test image is chosen at a residual quantile of its arm (median by
default).
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from ..cache import images as IMG
from ..common import env
from ..data import labels as L
from ..data.streams import ArmSpec, DEFAULT_ID_WNIDS, normalize_batch
from ..dicts import coders
from ..dicts.artifact import DictArtifact
from ..models import backbone

FONT, TITLE, AXLW = 34, 38, 2.0
#: Printed text size is font_pt * print_width_in / fig_width_in; --font-scale changes
#: font_pt and leaves figsize alone.


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dict", default="face-lam1-k16-s0-layer4-y10")
    ap.add_argument("--rows", nargs="+", default=["id", "ood"],
                    help="one row per entry: 'id' or 'ood'. Pass one for a single-image figure.")
    ap.add_argument("--corruption", default="gaussian_noise")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--n-exemplars", type=int, default=4)
    ap.add_argument("--quantile", type=float, default=0.5,
                    help="pick the test image at this quantile of its arm's residual (0.5 = median)")
    ap.add_argument("--n-samples", type=int, default=1,
                    help="with >1, write one figure per sample into --out-dir, at evenly "
                         "spaced residual quantiles in [0.05, 0.95]")
    ap.add_argument("--out-dir", default=None,
                    help="directory for the --n-samples batch. Filenames record the arm, "
                         "corruption, quantile and m(z).")
    ap.add_argument("--n-scan", type=int, default=400,
                    help="images scanned per arm to find the quantile")
    ap.add_argument("--verify", action="store_true", default=False,
                    help="also report how often the top-ranked concept names the "
                         "sample's true class on ID arms")
    ap.add_argument("--layout", default="wide", choices=["wide", "short"],
                    help="wide: image and topk concepts in a row, several exemplar crops "
                         "each. short: image at left with 2 concepts stacked to its "
                         "right, one crop each (a 3:2 tile).")
    ap.add_argument("--out-prefix", default="figs/concept_topk")
    ap.add_argument("--print-width", type=float, default=3.3)
    ap.add_argument("--use-tex", action="store_true", default=False)
    ap.add_argument("--font-scale", type=float, default=1.0)
    return ap.parse_args()


@torch.no_grad()
def fit_concepts(taps, fac, W, n_exemplars: int, dev):
    """Label every atom by the fit-set crops it maximally activates.

    Returns ``(exemplar_crops, label, purity)`` per atom. The label is the dominant ID
    class among the atom's top 40 images and the purity is that class's share.
    """
    spec = ArmSpec("id", None, None, "fit")
    x_all, y, _ = IMG.load_arm_images(spec)
    y = np.asarray(y)
    names = [L.IMAGENETTE[w][1] for w in DEFAULT_ID_WNIDS]

    codes = []
    for i in range(0, len(x_all), 64):
        xb = torch.from_numpy(np.ascontiguousarray(x_all[i:i + 64]))
        zmap, _ = backbone.spatial_and_gap(taps.g, normalize_batch(xb.to(dev)))
        B, C, H, Wd = zmap.shape
        tok = zmap.float().permute(0, 2, 3, 1).reshape(-1, C)
        codes.append(coders.code_nnls_fast(tok, fac, iters=200)
                     .clamp_min(0).reshape(B, H * Wd, -1).cpu())
    U = torch.cat(codes)                      # [N, H*W, k]
    npos = U.shape[1]
    side = int(round(npos ** 0.5))
    cell = x_all.shape[-1] // side

    crops, labels, purity = [], [], []
    for k in range(U.shape[2]):
        order = torch.argsort(U[:, :, k].flatten(), descending=True)
        seen, picked = set(), []
        for o in order.tolist():
            img, pos = o // npos, o % npos
            if img in seen:
                continue
            seen.add(img)
            picked.append((img, pos))
            if len(picked) >= max(n_exemplars, 40):
                break
        cnt = collections.Counter(names[y[i]] for i, _ in picked[:40])
        top, n = cnt.most_common(1)[0]
        labels.append(top)
        purity.append(n / len(picked[:40]))
        cs = []
        for img, pos in picked[:n_exemplars]:
            r, c = divmod(pos, side)
            cy, cx = int((r + 0.5) * cell), int((c + 0.5) * cell)
            y0, x0 = max(0, cy - cell), max(0, cx - cell)
            y1, x1 = min(x_all.shape[-2], cy + cell), min(x_all.shape[-1], cx + cell)
            crop = np.transpose(x_all[img][:, y0:y1, x0:x1], (1, 2, 0))
            # Border crops are clipped; resize so every crop has the same size.
            if crop.shape[:2] != (2 * cell, 2 * cell):
                crop = np.asarray(Image.fromarray(crop).resize((2 * cell, 2 * cell)))
            cs.append(crop)
        crops.append(cs)
    return crops, labels, purity


@torch.no_grad()
def pick_sample(taps, fac, W, spec, quantile, n_scan: int, dev):
    """Images at the given residual quantile(s) of the arm.

    ``quantile`` is a float or a sequence. Returns one
    ``(image, m, u, arm_median_m, quantile)`` tuple per quantile.
    """
    x_all, _, _ = IMG.load_arm_images(spec)
    idx = np.linspace(0, len(x_all) - 1, min(n_scan, len(x_all))).astype(int)
    res, codes = [], []
    for i in range(0, len(idx), 64):
        xb = torch.from_numpy(np.ascontiguousarray(x_all[idx[i:i + 64]]))
        _, z = backbone.spatial_and_gap(taps.g, normalize_batch(xb.to(dev)))
        z = z.float()
        u = coders.code_nnls_fast(z, fac, iters=200).clamp_min(0)
        res.append(((z - u @ W).norm(dim=1) / z.norm(dim=1).clamp_min(1e-9)).cpu())
        codes.append(u.cpu())
    res, codes = torch.cat(res), torch.cat(codes)
    order = torch.argsort(res)
    qs = [quantile] if isinstance(quantile, float) else list(quantile)
    out = []
    for q in qs:
        rank = int(order[int(q * (len(res) - 1))])
        out.append((np.transpose(x_all[idx[rank]], (1, 2, 0)), float(res[rank]),
                    codes[rank], float(res.median()), q))
    return out


@torch.no_grad()
def top1_match(taps, fac, spec, labels, dev, n_scan: int = 600):
    """How often the highest-coefficient atom names the sample's true class.

    Measured on ID arms, where a ground-truth class exists. Returns
    ``(top1_rate, top3_rate, n)``.
    """
    x_all, y, _ = IMG.load_arm_images(spec)
    y = np.asarray(y)
    names = [L.IMAGENETTE[w][1] for w in DEFAULT_ID_WNIDS]
    idx = np.linspace(0, len(x_all) - 1, min(n_scan, len(x_all))).astype(int)
    hit = hit3 = tot = 0
    for i in range(0, len(idx), 64):
        j = idx[i:i + 64]
        xb = torch.from_numpy(np.ascontiguousarray(x_all[j]))
        _, z = backbone.spatial_and_gap(taps.g, normalize_batch(xb.to(dev)))
        u = coders.code_nnls_fast(z.float(), fac, iters=200).clamp_min(0)
        t3 = torch.argsort(u, dim=1, descending=True)[:, :3].cpu().numpy()
        for row, yi in zip(t3, y[j]):
            true = names[yi]
            hit += labels[row[0]] == true
            hit3 += any(labels[k] == true for k in row)
            tot += 1
    return hit / tot, hit3 / tot, tot


def draw_short(fig, gs, img, m, u, crops, labels, title, fs, topk=2):
    """Compact block: the image at left, ``topk`` concepts stacked to its right.

    One exemplar crop per concept; the block is a 3:2 tile.
    """
    top = torch.argsort(u, descending=True)[:topk].tolist()
    share = u / u.sum().clamp_min(1e-9)

    # No text in this layout: m(z) and concept names go in the LaTeX caption, and
    # are printed to stdout and encoded in the filename.
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(AXLW * fs * 1.5)

    for i, k in enumerate(top):
        ax = fig.add_subplot(gs[i, 1])
        ax.imshow(crops[k][0])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(AXLW * fs)
    return [(k, labels[k], round(float(share[k]), 3)) for k in top]


def draw_row(ax_row, img, m, u, crops, labels, topk, title, fs):
    """One panel row: the test image, then its top-k concepts as source exemplars."""
    top = torch.argsort(u, descending=True)[:topk].tolist()
    share = u / u.sum().clamp_min(1e-9)

    ax = ax_row[0]
    ax.imshow(img)
    ax.set_title(f"{title}\n$m(z)={m:.2f}$", fontsize=TITLE * fs, pad=8 * fs)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(AXLW * fs * 1.5)

    for j, k in enumerate(top):
        ax = ax_row[j + 1]
        n = len(crops[k])
        side = int(np.ceil(np.sqrt(n)))
        h, w = crops[k][0].shape[:2]
        tile = np.ones((side * h, side * w, 3), dtype=np.uint8) * 255
        for t, cimg in enumerate(crops[k]):
            a, b = divmod(t, side)
            tile[a * h:a * h + cimg.shape[0], b * w:b * w + cimg.shape[1]] = cimg
        ax.imshow(tile)
        ax.set_title(f"concept {k}: {labels[k]}\n$u_{{{k}}}$ share $=${share[k]:.2f}",
                     fontsize=TITLE * fs * 0.78, pad=8 * fs)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(AXLW * fs)
    return [(k, labels[k], round(float(share[k]), 3)) for k in top]


def main() -> None:
    args = parse_args()
    fs = args.font_scale
    mpl.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
    mpl.rcParams["text.usetex"] = args.use_tex
    mpl.rcParams["font.size"] = FONT * fs
    mpl.rcParams["axes.linewidth"] = AXLW * fs
    # Embed TrueType (no Type 3 fonts).
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42

    dev = env.device()
    art = DictArtifact.load(Path("cache/dicts") / f"{args.dict}.pt")
    W = art.W.to(dev).float()
    fac = coders.NNLSFactors.build(W)
    _, taps = backbone.build("resnet34", tap=art.tap)

    print("labelling concepts from the fit set ...", flush=True)
    crops, labels, purity = fit_concepts(taps, fac, W, args.n_exemplars, dev)

    # --corruption "" / "clean" / "none" selects the uncorrupted arm.
    corr = None if args.corruption in ("", "clean", "none") else args.corruption
    sev = None if corr is None else args.severity
    specs = {"id": ArmSpec("id", corr, sev, "test"),
             "ood": ArmSpec("ood_ninco", corr, sev, "test")}
    title = {"id": "In-distribution", "ood": "Novel (NINCO)"}

    ncol = 1 + args.topk
    tag = f"{corr}-s{sev}" if corr else "clean"

    if args.n_samples > 1:
        outdir = Path(args.out_dir or "figs/concepts")
        outdir.mkdir(parents=True, exist_ok=True)
        # Evenly spaced quantiles, excluding the extreme tails.
        qs = list(np.linspace(0.05, 0.95, args.n_samples))
        for which in args.rows:
            for img, m, u, med, q in pick_sample(taps, fac, W, specs[which], qs,
                                                 args.n_scan, dev):
                if args.layout == "short":
                    fig = plt.figure(figsize=(9.0, 6.0))
                    gs = fig.add_gridspec(2, 2, width_ratios=[2, 1], wspace=0.05,
                                          hspace=0.10)
                    fig.patch.set_facecolor("white")
                    top = draw_short(fig, gs, img, m, u, crops, labels,
                                     title[which], fs)
                else:
                    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 5.6),
                                             squeeze=False)
                    fig.patch.set_facecolor("white")
                    top = draw_row(axes[0], img, m, u, crops, labels, args.topk,
                                   title[which], fs)
                # gridspec with a spanning cell is incompatible with tight_layout;
                # bbox_inches="tight" trims at save time.
                if args.layout != "short":
                    fig.tight_layout()
                name = f"{which}_{tag}_q{int(round(q * 100)):02d}_m{m:.3f}"
                for ext in ("png", "pdf"):
                    fig.savefig(outdir / f"{name}.{ext}",
                                dpi=200 if ext == "png" else None, bbox_inches="tight")
                plt.close(fig)
                print(f"  {name}   arm median m={med:.3f}   {top}", flush=True)
        print(f"[OK] {args.n_samples} x {len(args.rows)} panels -> {outdir}", flush=True)
        return

    nrow = len(args.rows)
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 5.6 * nrow), squeeze=False)
    fig.patch.set_facecolor("white")

    for r, which in enumerate(args.rows):
        img, m, u, med, _ = pick_sample(taps, fac, W, specs[which], args.quantile,
                                        args.n_scan, dev)[0]
        top = draw_row(axes[r], img, m, u, crops, labels, args.topk, title[which], fs)
        print(f"{which}: m(z)={m:.3f} (arm median {med:.3f})  top-{args.topk} atoms {top}",
              flush=True)

    if args.verify:
        print("\ntop-ranked concept vs. ground-truth class (chance = 1/|Y|):", flush=True)
        for lbl, sp in [("clean", ArmSpec("id", None, None, "fit")),
                        (f"{args.corruption} s{args.severity}",
                         ArmSpec("id", args.corruption, args.severity, "test"))]:
            a, b, n = top1_match(taps, fac, sp, labels, dev)
            print(f"  ID {lbl:<20s} top-1 {a:.3f}   top-3 {b:.3f}   (n={n})", flush=True)

    fig.tight_layout()
    out = Path(args.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    print(f"[OK] Saved: {out}.pdf and {out}.png")
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    sc = args.print_width / bb.width
    print(f"printed at {args.print_width:g}in wide ({bb.width:.1f}in saved): "
          f"titles {TITLE * fs * sc:.1f}pt")
    print("concept purities: " + ", ".join(f"{k}:{purity[k]:.2f}" for k in range(len(purity))))


if __name__ == "__main__":
    main()
