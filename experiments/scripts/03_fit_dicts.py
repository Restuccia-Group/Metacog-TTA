"""Fit every dictionary and report its reconstruction fidelity.

Check: FACE with ``lambda > 0`` should beat ``lambda = 0`` and NMF (CRAFT) on KL
fidelity at comparable MSE, as in the FACE paper. The script also reports the
amortization gap between coders, since ``tau`` is calibrated with the coder used
at test time.
"""

from __future__ import annotations

import argparse

import pandas as pd

from ..common import env
from ..common.paths import results_root
from ..dicts import coders, registry
from . import stage_common as SC


def main() -> int:
    ap = SC.common_args(argparse.ArgumentParser())
    ap.add_argument("--lams", nargs="+", type=float, default=list(registry.LAMBDAS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    args = ap.parse_args()

    tag = SC.label_space_tag(args)
    model, taps, fc1000, _ = SC.setup(args.tap)
    specs = SC.arm_specs(args)
    arms = SC.ensure_cached(specs, taps, fc1000, batch_size=args.batch_size)
    probe = SC.load_probe(tag)

    Z_fit = arms["fit"]["z"]
    print(f"label space {tag}; fitting on clean source activations: {tuple(Z_fit.shape)}")

    arts = registry.build_all(
        Z_fit,
        model,
        taps.h_from_vec,
        ranks=(args.rank,),
        lams=tuple(args.lams),
        seeds=tuple(args.seeds),
        steps=args.steps,
        tap=args.tap,
        label_space=tag,
    )

    rows = []
    for art in arts:
        f1000 = registry.fidelity(art, arms["id_clean"]["z"], taps.h_from_vec, label="h1000")
        fp = registry.fidelity(art, arms["id_clean"]["z"], probe, y=arms["id_clean"]["y"], label="probe9")
        rows.append(
            {
                "dict_name": art.name,
                "kind": art.kind,
                "rank": art.rank,
                "lam": art.lam,
                "lam_effective": art.meta.get("lam_effective"),
                "ev_clean": art.ev_clean,
                "fidelity_mse": f1000["mse"],
                "fidelity_kl": f1000["kl"],
                "agreement_h1000": f1000["agreement"],
                "agreement_probe": fp["agreement"],
                "acc_orig_probe": fp.get("acc_orig"),
                "acc_recon_probe": fp.get("acc_recon"),
                "seconds": art.meta.get("seconds"),
            }
        )
    registry.save_all(arts)
    df = pd.DataFrame(rows).sort_values(["kind", "lam"])
    out = results_root() / f"dictionaries-{tag}.csv"
    df.to_csv(out, index=False)
    print("\nDictionary fidelity (FACE with lam > 0 should have lower KL than NMF at similar MSE):")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    print(f"\nsaved -> {out}")

    print("\nResidual on clean source data under each coder:")
    ref = next((a for a in arts if a.kind == "face" and a.lam == 1.0), arts[0])
    Zd, Wd = Z_fit.to(env.device()).float(), ref.W.to(env.device()).float()
    for nm, U in (
        ("pinv (span)", coders.code_pinv(Zd, Wd)),
        ("nnls (cone)", coders.code_nnls(Zd, Wd)),
        ("optimized (fit-time)", coders.code_optimized(Zd, Wd, taps.h_from_vec, lam=ref.lam or 0.0, steps=300)),
    ):
        r = coders.residual(Zd, U, Wd)["ratio"]
        print(f"  {nm:<22} mean ||R||/||Z|| = {r.mean().item():.5f}  (p95 {r.quantile(0.95).item():.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
