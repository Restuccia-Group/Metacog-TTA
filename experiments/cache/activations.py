"""Cached ``layer4`` activations and 1000-way logits, one ``.pt`` per arm.

Each file holds ``z`` (GAP features), ``y``, ``logits1000`` and optionally the
spatial map ``zmap``. Features are float32 (no autocast). :func:`load_arm`
memory-maps the file, so only indexed rows are read.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..common import env
from ..common.paths import acts_root
from ..data.streams import ArmSpec, make_loader
from ..models import backbone


def arm_path(spec: ArmSpec) -> Path:
    return acts_root() / f"{spec.key()}.pt"


def _has_key(path: Path, key: str) -> bool:
    """Check a cached arm's keys without reading its tensors."""
    try:
        return key in torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:
        return False


@torch.no_grad()
def cache_arm(spec: ArmSpec, taps, fc1000, batch_size: int = 64, keep_spatial: bool = False,
              max_spatial: int = 2000, verbose: bool = True) -> Path:
    """Extract and cache ``z``, ``y``, ``logits1000`` (and ``zmap``) for one arm.

    ``zmap`` keeps the first ``max_spatial`` images of the arm. An existing cache
    without ``zmap`` is rebuilt when ``keep_spatial`` is set.
    """
    path = arm_path(spec)
    if path.exists() and (not keep_spatial or _has_key(path, "zmap")):
        return path

    zs, ys, lgs, maps, n_map = [], [], [], [], 0
    loader = make_loader(spec, batch_size=batch_size)
    for x, y, _ in loader:
        x = x.to(env.device(), non_blocking=True)
        zmap, z = backbone.spatial_and_gap(taps.g, x)
        lg = fc1000(z)
        zs.append(z.float().cpu())
        lgs.append(lg.float().cpu())
        ys.append(y)
        if keep_spatial and n_map < max_spatial:
            take = min(max_spatial - n_map, zmap.shape[0])
            maps.append(zmap[:take].float().cpu())
            n_map += take

    out = {
        "z": torch.cat(zs),
        "y": torch.cat(ys).long(),
        "logits1000": torch.cat(lgs),
    }
    if maps:
        out["zmap"] = torch.cat(maps)
    tmp = path.with_suffix(".pt.part")
    torch.save(out, tmp)
    tmp.rename(path)  # atomic, so an interrupted run leaves no partial cache
    if verbose:
        extra = f" zmap={tuple(out['zmap'].shape)}" if "zmap" in out else ""
        print(f"  cached {spec.key():44s} n={out['z'].shape[0]:5d}{extra}")
    return path


def load_arm(spec: ArmSpec) -> dict:
    path = arm_path(spec)
    if not path.exists():
        raise FileNotFoundError(f"{path}: run 02_cache_acts first (matching --loo-mode/--loo-fold)")
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def demo() -> None:
    from ..models import heads

    model, taps = backbone.build("resnet34", tap="layer4")
    fc1000 = heads.full_head(model)

    spec = ArmSpec("id", None, None, "calib", None, 4)
    p = arm_path(spec)
    p.unlink(missing_ok=True)
    cache_arm(spec, taps, fc1000, batch_size=8, verbose=False)
    a = load_arm(spec)
    assert a["z"].shape == (36, 512), a["z"].shape
    assert a["z"].dtype is torch.float32 and a["logits1000"].shape == (36, 1000)
    assert set(a["y"].tolist()) == set(range(9))
    assert "zmap" not in a

    mtime = p.stat().st_mtime_ns
    cache_arm(spec, taps, fc1000, batch_size=8, verbose=False)
    assert p.stat().st_mtime_ns == mtime, "second cache_arm rewrote the file"

    # keep_spatial adds zmap to an existing non-spatial cache
    cache_arm(spec, taps, fc1000, batch_size=8, keep_spatial=True, max_spatial=8, verbose=False)
    assert load_arm(spec)["zmap"].shape == (8, 512, 7, 7)

    ood = ArmSpec("ood_woof", None, None, "test", None, 2)
    arm_path(ood).unlink(missing_ok=True)
    cache_arm(ood, taps, fc1000, batch_size=8, verbose=False)
    assert (load_arm(ood)["y"] == -1).all(), "OOD arm labels are not all -1"

    p.unlink(missing_ok=True)
    arm_path(ood).unlink(missing_ok=True)
    print("activations: ok (shapes, dtypes, idempotence, spatial upgrade, OOD labels)")


if __name__ == "__main__":
    demo()
