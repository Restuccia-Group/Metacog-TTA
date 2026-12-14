"""Pre-decoded, pre-corrupted uint8 image cache.

Corruption synthesis is CPU-bound and the Stage 2 grid reuses the same arms many
times, so each arm is decoded and corrupted once and read back as raw bytes.

Layout, one directory per arm::

    cache/images/<spec.key()>/x.npy       uint8 (N, 3, 224, 224)
    cache/images/<spec.key()>/labels.pt   {"y", "is_id", "n"}, written last as the done marker

NCHW, so a batch slice goes to ``normalize_batch`` and the model without a permute.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..common.paths import cache_root
from ..data.streams import ArmSpec, make_loader, plan_mixture

#: 224 * 224 * 3 bytes per image.
BYTES_PER_IMAGE = 224 * 224 * 3


def images_root() -> Path:
    p = cache_root() / "images"
    p.mkdir(parents=True, exist_ok=True)
    return p


def arm_dir(spec: ArmSpec) -> Path:
    p = images_root() / spec.key()
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_arm_images(spec: ArmSpec, batch_size: int = 64, verbose: bool = True) -> Path:
    """Decode and corrupt an arm once into a uint8 ``.npy``. Idempotent."""
    d = arm_dir(spec)
    if (d / "labels.pt").exists():
        return d

    ds_loader = make_loader(spec, batch_size=batch_size, normalize=False)
    n = len(ds_loader.dataset)
    part = d / "x.npy.part"
    mm = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(n, 3, 224, 224))
    ys = torch.empty(n, dtype=torch.int64)
    i = 0
    for xb, yb, _ in ds_loader:
        k = yb.shape[0]
        mm[i : i + k] = xb.numpy()
        ys[i : i + k] = yb
        i += k
    assert i == n, f"{spec.key()}: wrote {i} of {n} images"
    mm.flush()
    del mm
    part.rename(d / "x.npy")  # atomic, so an interrupted run leaves no x.npy
    torch.save({"y": ys, "is_id": ys >= 0, "n": n}, d / "labels.pt")
    if verbose:
        print(f"  images {spec.key():44s} n={n:5d}  {n * BYTES_PER_IMAGE / 2**30:.2f} GB")
    return d


def load_arm_images(spec: ArmSpec) -> tuple[np.memmap, torch.Tensor, torch.Tensor]:
    """``(x_memmap, y, is_id)``. ``x`` stays on disk until indexed."""
    d = cache_arm_images(spec, verbose=False)
    meta = torch.load(d / "labels.pt", weights_only=True)
    return np.load(d / "x.npy", mmap_mode="r"), meta["y"], meta["is_id"]


def iter_arm(spec: ArmSpec, batch_size: int, shuffle: bool = False, seed: int | None = None):
    """Yield ``(x_uint8, y, is_id)`` batches, keeping the last partial batch.

    The shuffle is ``torch.randperm(n, generator=manual_seed(seed))``, the same call
    the Stage 2 evaluation path uses, so both score identical batches. With
    batch-statistic BN, batch composition affects accuracy, so the seed is required.
    """
    x, y, is_id = load_arm_images(spec)
    n = len(x)
    if shuffle:
        if seed is None:
            raise ValueError("shuffle=True needs a seed")
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    else:
        order = torch.arange(n)
    for i in range(0, n, batch_size):
        j = order[i : i + batch_size].numpy()
        yield torch.from_numpy(np.ascontiguousarray(x[j])), y[j], is_id[j]


class CachedMixture:
    """ID and OOD arms interleaved at contamination rate ``pi``, read from the cache."""

    def __init__(self, id_spec: ArmSpec, ood_spec: ArmSpec, pi: float, seed: int = 0):
        self.x_id, self.y_id, _ = load_arm_images(id_spec)
        self.x_ood, self.y_ood, _ = load_arm_images(ood_spec)
        # Planned up front so callers can log effective_pi and OOD exhaustion before iterating.
        self.order, self.effective_pi, self.ood_exhausted = plan_mixture(
            len(self.x_id), len(self.x_ood), pi, seed
        )

    def __len__(self) -> int:
        return len(self.order)

    def batches(self, batch_size: int, drop_last: bool = True):
        n = len(self.order)
        stop = (n // batch_size) * batch_size if drop_last else n
        for i in range(0, stop, batch_size):
            chunk = self.order[i : i + batch_size]
            xs = np.stack([(self.x_id if s == 0 else self.x_ood)[k] for s, k in chunk])
            ys = torch.tensor([(self.y_id if s == 0 else self.y_ood)[k] for s, k in chunk],
                              dtype=torch.int64)
            yield torch.from_numpy(xs), ys, ys >= 0


def demo() -> None:
    import shutil

    spec = ArmSpec("id", "gaussian_noise", 3, "test", None, 4)
    ood = ArmSpec("ood_woof", "gaussian_noise", 3, "test", None, 4)
    for s in (spec, ood):
        shutil.rmtree(arm_dir(s), ignore_errors=True)

    d = cache_arm_images(spec, verbose=False)
    x, y, is_id = load_arm_images(spec)
    assert x.dtype == np.uint8 and x.shape == (36, 3, 224, 224), (x.dtype, x.shape)
    assert is_id.all() and set(y.tolist()) == set(range(9))

    mtime = (d / "labels.pt").stat().st_mtime_ns
    cache_arm_images(spec, verbose=False)
    assert (d / "labels.pt").stat().st_mtime_ns == mtime, "second call re-synthesised"

    # every image is yielded once, shuffled or not
    plain = list(iter_arm(spec, 8))
    assert sum(len(b[1]) for b in plain) == 36
    shuf = list(iter_arm(spec, 8, shuffle=True, seed=7))
    assert sum(len(b[1]) for b in shuf) == 36
    assert sorted(torch.cat([b[1] for b in shuf]).tolist()) == sorted(y.tolist())
    again = list(iter_arm(spec, 8, shuffle=True, seed=7))
    assert all(torch.equal(a[0], b[0]) for a, b in zip(shuf, again)), "shuffle not reproducible"
    assert not all(torch.equal(a[0], b[0]) for a, b in zip(shuf, plain)), "shuffle did nothing"

    cache_arm_images(ood, verbose=False)
    mix = CachedMixture(spec, ood, 0.25, seed=0)
    assert abs(mix.effective_pi - 12 / 48) < 1e-9, mix.effective_pi
    assert len(mix) == 48 and not mix.ood_exhausted
    got = [b for b in mix.batches(16, drop_last=True)]
    assert len(got) == 3 and all(b[0].shape == (16, 3, 224, 224) for b in got)
    n_ood = sum(int((~b[2]).sum()) for b in got)
    assert n_ood == 12, n_ood

    for s in (spec, ood):
        shutil.rmtree(arm_dir(s), ignore_errors=True)
    print("images: ok (memmap shape, idempotence, protocol shuffle, mixture composition)")


if __name__ == "__main__":
    demo()
