"""Shared argument parsing, setup and artifact naming for the stage scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..cache.activations import cache_arm, load_arm
from ..common.paths import cache_root
from ..data import labels as L
from ..data.streams import ArmSpec
from ..models import backbone, heads

def label_space_tag(args) -> str:
    """``y{C}`` for the full run, ``y{C}f{fold}`` under --loo-mode.

    The tag is part of dictionary and probe filenames, so LOO and full runs keep
    separate artifacts.
    """
    if is_loo_run(args):
        return f"y{n_id_classes(args)}f{args.loo_fold}"
    return f"y{n_id_classes(args)}"


def is_loo_run(args) -> bool:
    """True when Y is restricted to a LOO fold."""
    return bool(getattr(args, "loo_mode", False)) or "ood_loo" in getattr(args, "ood", [])


def loo_fold_for_run(args) -> int | None:
    """The fold to propagate to every arm, or None outside LOO mode."""
    return args.loo_fold if is_loo_run(args) else None


def probe_path(tag: str = "y10") -> Path:
    return cache_root() / f"probe-{tag}.pt"


def common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--tap", default="layer4")
    ap.add_argument("--corruptions", nargs="+", default=["gaussian_noise", "defocus_blur", "fog", "contrast"])
    ap.add_argument("--severities", nargs="+", type=int, default=[3])
    ap.add_argument("--ood", nargs="+", default=["ood_ninco"])
    ap.add_argument("--loo-fold", type=int, default=0)
    ap.add_argument(
        "--loo-mode",
        action="store_true",
        help="restrict Y to the fold's fit classes for every arm (required for ood_loo)",
    )
    ap.add_argument(
        "--task-head", default="h1000", choices=["h1000", "sliced", "probe"],
        # The paper uses h1000; sliced and probe are ablations.
        help="task head: h1000 (pretrained 1000-way fc), sliced (fc rows for the ID "
             "classes) or probe (linear probe fit on calib)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=22000)
    ap.add_argument("--limit-per-class", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    return ap


def setup(tap: str = "layer4"):
    """Label space, frozen backbone, taps and the 1000-way head."""
    L.verify_indices()
    from ..data import streams as S

    class_idx = L.imagenette_class_indices(S.DEFAULT_ID_WNIDS)
    model, taps = backbone.build("resnet34", tap=tap)
    fc1000 = heads.full_head(model)
    return model, taps, fc1000, class_idx


def arm_specs(args) -> dict[str, ArmSpec]:
    """Fit/calib arms plus the full {ID,OOD} x {clean,corrupted} factorial.

    Under ``--loo-mode`` the fold is set on every arm, so the dictionary, head and
    ID arms all use the fold's fit classes and ``ood_loo`` holds the held-out ones.
    """
    cap = args.limit_per_class
    fold = loo_fold_for_run(args)

    if "ood_loo" in args.ood and not is_loo_run(args):
        raise SystemExit("ood_loo requires --loo-mode")

    specs: dict[str, ArmSpec] = {
        "fit": ArmSpec("id", None, None, "fit", fold, cap),
        "calib": ArmSpec("id", None, None, "calib", fold, cap),
        "id_clean": ArmSpec("id", None, None, "test", fold, cap),
    }
    for c in args.corruptions:
        for s in args.severities:
            specs[f"id_{c}_s{s}"] = ArmSpec("id", c, s, "test", fold, cap)
    for dom in args.ood:
        specs[f"{dom}_clean"] = ArmSpec(dom, None, None, "test", fold, cap)
        for c in args.corruptions:
            for s in args.severities:
                specs[f"{dom}_{c}_s{s}"] = ArmSpec(dom, c, s, "test", fold, cap)
    return specs


def id_wnids_for_run(args) -> list[str]:
    """WNIDs of the ID label space for this run (all ID classes, or a LOO fit set)."""
    from ..data import labels as L
    from ..data import streams as S

    if is_loo_run(args):
        return L.loo_split(args.loo_fold, S.DEFAULT_ID_WNIDS)[0]
    return list(S.DEFAULT_ID_WNIDS)


def id_class_indices(args) -> list[int]:
    """ImageNet-1k indices of the run's ID label space, ascending."""
    from ..data import labels as L

    return sorted(L.IMAGENETTE[w][0] for w in id_wnids_for_run(args))


def n_id_classes(args) -> int:
    """Size of the ID label space for this run."""
    return len(id_wnids_for_run(args))


def ensure_cached(specs: dict[str, ArmSpec], taps, fc1000, batch_size: int = 64, **kw) -> dict[str, dict]:
    for spec in specs.values():
        cache_arm(spec, taps, fc1000, batch_size=batch_size, **kw)
    return {k: load_arm(v) for k, v in specs.items()}


def save_probe(head: torch.nn.Linear, tag: str = "y10") -> Path:
    p = probe_path(tag)
    torch.save({"state_dict": head.state_dict(), "in_features": head.in_features, "out_features": head.out_features}, p)
    return p


def load_probe(tag: str = "y10") -> torch.nn.Linear:
    p = probe_path(tag)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; run 01_probe_head.py first (with matching --loo-mode/--loo-fold)")
    d = torch.load(p, map_location="cpu", weights_only=False)
    head = torch.nn.Linear(d["in_features"], d["out_features"])
    head.load_state_dict(d["state_dict"])
    from ..common import env

    return head.to(env.device()).eval()


def dict_name(kind: str, tag: str, rank: int, tap: str = "layer4", seed: int = 0) -> str:
    """Artifact name for a dictionary; ``rank`` comes from ``--rank``."""
    return f"{kind}-k{rank}-s{seed}-{tap}-{tag}"


def task_head(args, fc1000, class_idx: list[int], tag: str):
    """``(module, monitor_key, y_map)`` for the run's task head.

    ``y_map`` maps the arms' compact ID labels (0..C-1) into the head's output
    space: ``class_idx`` for the 1000-way head, None (identity) for the C-way heads.
    """
    from ..models import heads as H

    if args.task_head == "h1000":
        return fc1000, "h1000", torch.tensor(class_idx)
    if args.task_head == "sliced":
        h = H.restricted_head(fc1000, class_idx)
        return h, f"sliced{h.out_features}", None
    h = load_probe(tag)
    return h, f"probe{h.out_features}", None


def map_targets(y: torch.Tensor, y_map: torch.Tensor | None) -> torch.Tensor:
    return y if y_map is None else y_map.to(y.device)[y.clamp_min(0)]
