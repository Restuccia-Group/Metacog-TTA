"""Evaluation arms: which images, with which corruption, under which label space.

An :class:`ArmSpec` names one evaluation arm and is the cache key for both the
activation cache and the corrupted-image cache. :func:`split_files` defines the
fit / calib / test partition; the calib slice is held out of the pool that a
reseeded fit split draws from, so fit and calib stay disjoint.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..common import env, seeding
from . import corruptions as C
from . import download
from . import labels as L

#: ``fit`` and ``calib`` come out of the train split; ``test`` is the whole val
#: directory.
FIT_PER_CLASS = 200
CALIB_PER_CLASS = 120

RESIZE, CROP = 256, 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

#: Fixed entropy so the per-image corruption seed depends only on (arm, index),
#: independent of worker assignment, batch order and PYTHONHASHSEED.
_SEED_ENTROPY = 0x5EED_C0DE

_norm_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


@dataclass(frozen=True)
class ArmSpec:
    """One evaluation arm. Frozen because it is used as a dict key and a cache filename."""

    domain: str  # "id" | "ood_ninco" | "ood_woof" | "ood_loo" | "ood_synth_{noise,shuffle}"
    corruption: str | None
    severity: int | None
    split: str  # "fit" | "calib" | "test"
    loo_fold: int | None = None
    limit_per_class: int | None = None
    fit_seed: int | None = None

    def key(self) -> str:
        """Filesystem-safe cache key, unique per arm."""
        parts = [self.domain, self.split, self.corruption or "clean", f"s{self.severity or 0}"]
        if self.loo_fold is not None:
            parts.append(f"f{self.loo_fold}")
        if self.limit_per_class is not None:
            parts.append(f"n{self.limit_per_class}")
        if self.fit_seed is not None:
            parts.append(f"fs{self.fit_seed}")
        return "-".join(parts)


#: ID label space: all ten Imagenette classes.
DEFAULT_ID_WNIDS = L.IMAGENETTE_WNIDS_10


def id_wnids(spec: ArmSpec) -> list[str]:
    """The run's ID classes, after any LOO restriction."""
    if spec.loo_fold is not None:
        return L.loo_split(spec.loo_fold, DEFAULT_ID_WNIDS)[0]
    return DEFAULT_ID_WNIDS


def wnids_for(spec: ArmSpec) -> list[str]:
    """Classes contributing to this arm.  For NINCO these are class directory names."""
    if spec.domain == "id":
        return id_wnids(spec)
    if spec.domain == "ood_loo":
        if spec.loo_fold is None:
            raise ValueError("ood_loo needs a loo_fold (see stage_common.arm_specs)")
        return L.loo_split(spec.loo_fold, DEFAULT_ID_WNIDS)[1]
    if spec.domain == "ood_ninco":
        # Class directories are read from disk; LOO folds apply to ID classes only.
        return download.ninco_classes()
    if spec.domain == "ood_woof":
        return L.IMAGEWOOF_WNIDS
    if spec.domain.startswith("ood_synth"):
        return []
    raise ValueError(f"unknown domain {spec.domain!r}")


def _dataset_of(spec: ArmSpec) -> str:
    return {"ood_woof": "imagewoof", "ood_ninco": "ninco"}.get(spec.domain, "imagenette")


def split_files(dataset: str, wnid: str, split: str, fit_seed: int | None = None) -> list[Path]:
    """Three-way partition of one class.

    ``fit``   train[:200], or with ``fit_seed`` a 200-image draw from train minus calib
    ``calib`` train[200:320], fixed
    ``test``  the whole val directory

    The seeded draw is deterministic per (seed, class).
    """
    if dataset == "ninco":
        # NINCO has no train/val split and is used for evaluation only.
        if split != "test":
            raise ValueError(f"NINCO is test-only, got split={split!r}")
        return download.ninco_files(wnid)
    if split == "test":
        return sorted((download.root(dataset, "val") / wnid).glob("*.JPEG"))

    train = sorted((download.root(dataset, "train") / wnid).glob("*.JPEG"))
    if split == "calib":
        return train[FIT_PER_CLASS : FIT_PER_CLASS + CALIB_PER_CLASS]
    if split != "fit":
        raise ValueError(f"unknown split {split!r}")
    if fit_seed is None:
        return train[:FIT_PER_CLASS]
    # Resample fit from train minus calib, so the dictionary and the probe see disjoint images.
    pool = train[:FIT_PER_CLASS] + train[FIT_PER_CLASS + CALIB_PER_CLASS :]
    rng = np.random.default_rng([fit_seed, L.ALL_WNIDS.index(wnid)])
    take = min(FIT_PER_CLASS, len(pool))
    return [pool[i] for i in sorted(rng.permutation(len(pool))[:take])]


def items(spec: ArmSpec) -> list[tuple[Path, int]]:
    """``(path, label)`` for the arm, grouped by class in wnid order.

    Labels are dense indices into ``Y``, or -1 for OOD. Callers that need mixed-class
    batches (for BN statistics) shuffle with a fixed permutation.
    """
    dense = {w: i for i, w in enumerate(id_wnids(spec))}
    dataset = _dataset_of(spec)
    out: list[tuple[Path, int]] = []
    for wnid in wnids_for(spec):
        files = split_files(dataset, wnid, spec.split, spec.fit_seed)
        if spec.limit_per_class is not None:
            files = files[: spec.limit_per_class]
        y = dense.get(wnid, -1)
        out.extend((f, y) for f in files)
    return out


def normalize_batch(x: torch.Tensor) -> torch.Tensor:
    """uint8 (..., C, H, W) -> normalised float32 on the input's device.

    Shared by the per-item CPU path and the per-batch GPU path.
    """
    dev = x.device
    if dev not in _norm_cache:
        _norm_cache[dev] = (
            torch.tensor(MEAN, device=dev).view(-1, 1, 1),
            torch.tensor(STD, device=dev).view(-1, 1, 1),
        )
    mean, std = _norm_cache[dev]
    return (x.float().div_(255.0) - mean) / std


def _load_uint8(path: Path) -> np.ndarray:
    """Decode, Resize(256), CenterCrop(224) -> uint8 HWC."""
    with Image.open(path) as im:
        im = im.convert("RGB")  # NINCO ships greyscale and RGBA images too
        w, h = im.size
        scale = RESIZE / min(w, h)
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
        w, h = im.size
        left, top = (w - CROP) // 2, (h - CROP) // 2
        return np.asarray(im.crop((left, top, left + CROP, top + CROP)), dtype=np.uint8)


class ArmDataset(Dataset):
    """Yields ``(x, y, is_id)``. ``x`` is normalised float32, or uint8 with ``normalize=False``."""

    def __init__(self, spec: ArmSpec, normalize: bool = True):
        self.spec = spec
        self.normalize = normalize
        self.synth = spec.domain.startswith("ood_synth")
        if self.synth:
            # Synthetic controls, sized to match the corresponding ID arm.
            self.entries = [(p, -1) for p, _ in items(replace(spec, domain="id"))]
        else:
            self.entries = items(spec)
        self._key_crc = zlib.crc32(spec.key().encode())

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i: int):
        path, y = self.entries[i]
        rng = np.random.default_rng([_SEED_ENTROPY, self._key_crc, i])
        if self.spec.domain == "ood_synth_noise":
            img = rng.integers(0, 256, (CROP, CROP, 3), dtype=np.uint8)
        else:
            img = _load_uint8(path)
            if self.spec.domain == "ood_synth_shuffle":
                img = _shuffle_patches(img, rng)
        if self.spec.corruption is not None:
            img = C.apply(img, self.spec.corruption, self.spec.severity, rng)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        if self.normalize:
            x = normalize_batch(x)
        return x, y, y >= 0


def _shuffle_patches(img: np.ndarray, rng: np.random.Generator, patch: int = 16) -> np.ndarray:
    """Permute 16x16 patches: removes semantics, keeps low-level statistics."""
    n = CROP // patch
    blocks = img.reshape(n, patch, n, patch, 3).transpose(0, 2, 1, 3, 4).reshape(n * n, patch, patch, 3)
    blocks = blocks[rng.permutation(n * n)]
    return blocks.reshape(n, n, patch, patch, 3).transpose(0, 2, 1, 3, 4).reshape(CROP, CROP, 3)


def make_dataset(spec: ArmSpec, normalize: bool = True) -> ArmDataset:
    return ArmDataset(spec, normalize=normalize)


def _worker_init(worker_id: int) -> None:
    # One intra-op thread per worker avoids CPU oversubscription during corruption synthesis.
    torch.set_num_threads(1)
    seeding.worker_init(worker_id)


def make_loader(spec: ArmSpec, batch_size: int = 64, shuffle: bool = False,
                normalize: bool = True, **kw) -> DataLoader:
    ds = make_dataset(spec, normalize=normalize)
    kw.setdefault("num_workers", env.num_workers())
    kw.setdefault("drop_last", False)
    if kw["num_workers"] > 0:
        kw.setdefault("prefetch_factor", 4)
        kw.setdefault("persistent_workers", False)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      worker_init_fn=_worker_init, **kw)


def plan_mixture(n_id: int, n_ood: int, pi: float, seed: int) -> tuple[list[tuple[int, int]], float, bool]:
    """Interleave every ID image with enough OOD to hit contamination rate ``pi``.

    All ID images are kept and OOD images are added, so the scored ID population is
    the same for every ``pi``. Returns ``(order, effective_pi, ood_exhausted)`` where order is [(src, idx)]
    with src 0 = ID, 1 = OOD.
    """
    if not 0.0 <= pi < 1.0:
        raise ValueError(f"pi must be in [0, 1), got {pi}")
    want = 0 if pi <= 0 else int(round(pi / (1.0 - pi) * n_id))
    used = min(want, n_ood)
    exhausted = want > n_ood
    rng = np.random.default_rng([seed, n_id, used])
    order = [(0, i) for i in range(n_id)] + [(1, int(i)) for i in rng.permutation(n_ood)[:used]]
    order = [order[i] for i in rng.permutation(len(order))]
    return order, (used / (n_id + used) if n_id + used else 0.0), exhausted


def demo() -> None:
    n = lambda s: len(make_dataset(s))  # noqa: E731

    # Arm sizes check the label space, split policy and extract together.
    # ID test is the whole Imagenette val split.
    assert n(ArmSpec("id", None, None, "test")) == 3925, n(ArmSpec("id", None, None, "test"))
    assert n(ArmSpec("id", None, None, "fit")) == 2000
    assert n(ArmSpec("id", None, None, "calib")) == 1200
    assert n(ArmSpec("id", None, None, "test", 0)) + n(ArmSpec("ood_loo", None, None, "test", 0)) == 3925
    assert n(ArmSpec("id", None, None, "fit", 0)) == 1000

    # NINCO: the ImageNet-disjoint OOD arm, test-only.
    n_ninco = n(ArmSpec("ood_ninco", None, None, "test"))
    assert n_ninco > 1000, n_ninco
    try:
        make_dataset(ArmSpec("ood_ninco", None, None, "calib"))
        raise AssertionError("NINCO accepted a calib split")
    except ValueError:
        pass

    # Nine-class label space with Imagewoof as OOD.
    global DEFAULT_ID_WNIDS
    saved = DEFAULT_ID_WNIDS
    DEFAULT_ID_WNIDS = L.IMAGENETTE_WNIDS_9
    try:
        assert n(ArmSpec("id", None, None, "test")) == 3530
        assert n(ArmSpec("ood_woof", None, None, "test")) == 3929
        assert n(ArmSpec("id", None, None, "fit")) == 1800
        assert n(ArmSpec("id", None, None, "calib")) == 1080
        assert n(ArmSpec("id", None, None, "test", 0)) == 1933
        assert n(ArmSpec("ood_loo", None, None, "test", 0)) == 1597
    finally:
        DEFAULT_ID_WNIDS = saved

    # fit, calib and test are disjoint for every fit seed.
    test = {p for p, _ in items(ArmSpec("id", None, None, "test"))}
    calib = {p for p, _ in items(ArmSpec("id", None, None, "calib"))}
    for s in (None, 0, 7, 19):
        fit = {p for p, _ in items(ArmSpec("id", None, None, "fit", fit_seed=s))}
        assert len(fit) == 2000, (s, len(fit))
        assert not fit & calib, f"fit seed {s} overlaps calib"
        assert not fit & test, f"fit seed {s} overlaps test"

    f0 = items(ArmSpec("id", None, None, "fit", fit_seed=0))
    assert f0 == items(ArmSpec("id", None, None, "fit", fit_seed=0)), "fit draw not deterministic"
    assert f0 != items(ArmSpec("id", None, None, "fit", fit_seed=1)), "fit_seed does not resample"

    assert {y for _, y in items(ArmSpec("id", None, None, "test"))} == set(range(10))
    assert {y for _, y in items(ArmSpec("id", None, None, "test", 0))} == set(range(5))
    assert {y for _, y in items(ArmSpec("ood_ninco", None, None, "test"))} == {-1}
    assert ArmSpec("id", "fog", 3, "test").key() == "id-test-fog-s3"

    # mixture arithmetic
    order, eff, ex = plan_mixture(1000, 1000, 0.25, 0)
    assert len(order) == 1000 + 333 and abs(eff - 333 / 1333) < 1e-12 and not ex
    assert sum(1 for s, _ in order if s == 0) == 1000, "not every ID image kept"
    _, _, ex = plan_mixture(1000, 10, 0.5, 0)
    assert ex, "exhaustion not reported"

    # one real batch end to end
    x, y, is_id = make_dataset(ArmSpec("id", "gaussian_noise", 3, "test", None, 2))[0]
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    xu, _, _ = make_dataset(ArmSpec("id", "gaussian_noise", 3, "test", None, 2), normalize=False)[0]
    assert xu.dtype == torch.uint8
    x, _, _ = make_dataset(ArmSpec("ood_ninco", "fog", 3, "test", None, 1))[0]
    assert x.shape == (3, 224, 224), x.shape
    print(f"streams: ok (y10 arms + NINCO with {n_ninco} images, nine-class arms, "
          "splits disjoint under every seed)")


if __name__ == "__main__":
    demo()
