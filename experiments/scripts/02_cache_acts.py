"""Cache backbone activations for every arm.

With ``--check-monotonicity`` it also checks that probe accuracy decreases with
corruption severity (clean > sev1 > sev3 > sev5) for each corruption.
"""

from __future__ import annotations

import argparse

import torch

from ..cache.activations import cache_arm, load_arm
from ..common import env
from ..data.streams import ArmSpec
from . import stage_common as SC


def main() -> int:
    ap = SC.common_args(argparse.ArgumentParser())
    ap.add_argument("--keep-spatial", action="store_true")
    ap.add_argument("--max-spatial", type=int, default=2000)
    ap.add_argument("--check-monotonicity", action="store_true")
    args = ap.parse_args()

    model, taps, fc1000, class_idx = SC.setup(args.tap)
    specs = SC.arm_specs(args)
    print(f"{len(specs)} arms")
    arms = SC.ensure_cached(
        specs, taps, fc1000, batch_size=args.batch_size, keep_spatial=args.keep_spatial, max_spatial=args.max_spatial
    )

    if args.check_monotonicity:
        probe = SC.load_probe(SC.label_space_tag(args))
        print("\nAccuracy by corruption severity (should decrease with severity):")
        base = arms["id_clean"]
        with torch.no_grad():
            acc0 = float(
                (probe(base["z"].to(env.device()).float()).argmax(-1).cpu() == base["y"]).float().mean()
            )
        for c in args.corruptions:
            accs = [("clean", acc0)]
            for s in sorted(args.severities):
                spec = ArmSpec("id", c, s, "test", None, args.limit_per_class)
                cache_arm(spec, taps, fc1000, batch_size=args.batch_size)
                a = load_arm(spec)
                with torch.no_grad():
                    acc = float((probe(a["z"].to(env.device()).float()).argmax(-1).cpu() == a["y"]).float().mean())
                accs.append((f"s{s}", acc))
            seq = " > ".join(f"{k} {v:.3f}" for k, v in accs)
            ok = all(accs[i][1] >= accs[i + 1][1] - 1e-6 for i in range(len(accs) - 1))
            print(f"  {c:<20} {seq}   {'OK' if ok else 'NON-MONOTONE'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
