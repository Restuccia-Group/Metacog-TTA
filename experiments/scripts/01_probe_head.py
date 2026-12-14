"""Fit the |Y|-way linear probe head on the ``calib`` split.

Check: the probe should exceed 95% accuracy on clean Imagenette val. The ``fit``
split (used by the dictionary) and ``test`` are held out from probe training.
"""

from __future__ import annotations

import argparse

import torch

from ..cache.activations import cache_arm, load_arm
from ..common import env
from ..data.streams import ArmSpec
from ..models import heads
from . import stage_common as SC


def main() -> int:
    ap = SC.common_args(argparse.ArgumentParser())
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    tag = SC.label_space_tag(args)
    # LOO fold for this run, or None (see stage_common.is_loo_run).
    fold = SC.loo_fold_for_run(args)
    model, taps, fc1000, class_idx = SC.setup(args.tap)
    class_idx = SC.id_class_indices(args)
    print(f"label space: {tag}  ({len(class_idx)} classes)")
    calib = ArmSpec("id", None, None, "calib", fold, args.limit_per_class)
    test = ArmSpec("id", None, None, "test", fold, args.limit_per_class)
    for s in (calib, test):
        cache_arm(s, taps, fc1000, batch_size=64)
    a_calib, a_test = load_arm(calib), load_arm(test)

    probe = heads.fit_linear_probe(
        a_calib["z"], a_calib["y"], n_classes=len(class_idx), epochs=args.epochs, verbose=True
    )
    acc = heads.accuracy(probe, a_test["z"], a_test["y"])
    print(f"\nprobe{len(class_idx)} clean val accuracy: {acc:.4f}   (expected > 0.95)")

    sliced = heads.restricted_head(fc1000, class_idx)
    with torch.no_grad():
        lg = sliced(a_test["z"].to(env.device()).float()).cpu()
    print(f"sliced{len(class_idx)} clean val accuracy: {(lg.argmax(-1) == a_test['y']).float().mean():.4f}   (ablation)")

    p = SC.save_probe(probe, tag)
    print(f"saved -> {p}")
    if acc <= 0.95 and args.limit_per_class is None:
        print("Check failed: probe accuracy below 0.95 on clean val.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
