"""Download and extract Imagenette, Imagewoof and NINCO.

NINCO (Bitterwolf et al. 2023) is the OOD set: its classes exclude ImageNet-1k
objects, so the backbone had no supervised label for any of them. The -320
Imagenette/Imagewoof archives suffice because every image is resized to 256 and
center-cropped to 224. Val image counts are checked after extraction.
"""

from __future__ import annotations

import shutil
import tarfile
import urllib.request
from pathlib import Path

from ..common.paths import data_root

BASE = "https://s3.amazonaws.com/fast-ai-imageclas"
#: dataset -> (archive name, extracted directory name)
ARCHIVES = {
    "imagenette": ("imagenette2-320.tgz", "imagenette2-320"),
    "imagewoof": ("imagewoof2-320.tgz", "imagewoof2-320"),
}
#: Expected val image counts, checked after extraction.
EXPECT_VAL = {"imagenette_val": 3925, "imagewoof_val": 3929}

#: NINCO, Zenodo record 8013288. One flat set of OOD classes with no train/val split.
NINCO_URL = "https://zenodo.org/records/8013288/files/NINCO_all.tar.gz?download=1"
NINCO_ARCHIVE = "NINCO_all.tar.gz"
#: Subdirectory with the ImageNet-disjoint classes; the other benchmark subsets
#: in the archive are unused.
NINCO_SUBDIR = "NINCO_OOD_classes"
_ninco_classes: list[str] | None = None


def ninco_root() -> Path:
    """Directory whose children are the NINCO OOD class folders."""
    for base in (data_root() / "NINCO", data_root()):
        cand = base / NINCO_SUBDIR
        if cand.is_dir():
            return cand
    raise FileNotFoundError(
        f"{NINCO_SUBDIR} not found under {data_root()}; run ensure_ninco() first"
    )


def ninco_classes() -> list[str]:
    """Sorted NINCO class directory names, read from disk and cached."""
    global _ninco_classes
    if _ninco_classes is None:
        _ninco_classes = sorted(d.name for d in ninco_root().iterdir() if d.is_dir())
    return _ninco_classes


def ensure_ninco() -> Path:
    """Download and extract NINCO if absent. Returns the OOD-class root."""
    try:
        return ninco_root()
    except FileNotFoundError:
        pass
    tgz = data_root() / NINCO_ARCHIVE
    if not tgz.exists():
        print(f"  downloading {NINCO_ARCHIVE} (1.8 GB) ...", flush=True)
        _fetch(NINCO_URL, tgz)
    print(f"  extracting {NINCO_ARCHIVE} ...", flush=True)
    with tarfile.open(tgz) as t:
        t.extractall(data_root(), filter="data")
    return ninco_root()


def root(dataset: str, split: str) -> Path:
    """Directory holding one split's per-wnid class folders."""
    if dataset not in ARCHIVES:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {sorted(ARCHIVES)}")
    if split not in ("train", "val"):
        raise ValueError(f"unknown split {split!r}; expected 'train' or 'val'")
    return data_root() / ARCHIVES[dataset][1] / split


def _fetch(url: str, dest: Path) -> None:
    """Download to a .part file and rename on completion, so an interrupted
    download leaves no file at ``dest``."""
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    part.rename(dest)


def ensure_all(keep_archives: bool = False, with_ninco: bool = True) -> dict[str, Path]:
    """Download and extract the datasets if absent. Returns split roots.

    Idempotent: a second call only re-runs the count check.
    """
    out: dict[str, Path] = {}
    for ds, (archive, dirname) in ARCHIVES.items():
        target = data_root() / dirname
        if not (target / "val").is_dir():
            tgz = data_root() / archive
            if not tgz.exists():
                print(f"  downloading {archive} ...", flush=True)
                _fetch(f"{BASE}/{archive}", tgz)
            print(f"  extracting {archive} ...", flush=True)
            with tarfile.open(tgz) as t:
                t.extractall(data_root(), filter="data")
            if not keep_archives:
                tgz.unlink()
        for split in ("train", "val"):
            out[f"{ds}_{split}"] = target / split

    for key, path in out.items():
        n = sum(1 for _ in path.rglob("*.JPEG"))
        expected = EXPECT_VAL.get(key)
        if expected is not None and n != expected:
            raise AssertionError(
                f"{key}: found {n} JPEGs, expected {expected}. "
                f"Delete {path.parent} and re-run."
            )
    if with_ninco:
        out["ninco_test"] = ensure_ninco()
    return out


#: NINCO mixes formats and extension case (including one .gif); all count toward
#: the published 5879 images.
NINCO_EXTS = (".jpg", ".jpeg", ".png", ".gif")
NINCO_EXPECT = (64, 5879)  # (classes, images), as published


def ninco_files(cls: str) -> list[Path]:
    """Images for one NINCO class."""
    d = ninco_root() / cls
    return sorted(f for f in d.iterdir() if f.suffix.lower() in NINCO_EXTS)


def demo() -> None:
    paths = ensure_all()
    for k, v in sorted(paths.items()):
        n = sum(1 for _ in v.rglob("*") if _.is_file())
        n_cls = sum(1 for d in v.iterdir() if d.is_dir())
        print(f"  {k:18s} {n:5d} files  {n_cls:3d} classes  {v}")
    classes = ninco_classes()
    n_ninco = sum(len(ninco_files(c)) for c in classes)
    print(f"  NINCO: {len(classes)} classes, {n_ninco} images")
    assert (len(classes), n_ninco) == NINCO_EXPECT, \
        f"NINCO is {len(classes)} classes / {n_ninco} images, expected {NINCO_EXPECT}"
    # the second call is a no-op
    again = ensure_all()
    assert again == paths
    print("download: ok (val counts match, NINCO present, second call is a no-op)")


if __name__ == "__main__":
    demo()
