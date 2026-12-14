"""ImageNet-C corruptions (Hendrycks and Dietterich 2019) via ``imagecorruptions``.

The ``imagecorruptions==1.1.2`` pin (with ``setuptools<81``) and the ``np.float_``
shim are required for reproducible corruptions. The package draws from NumPy's
legacy global RNG; :func:`apply` seeds it from the caller's ``Generator``.
"""

from __future__ import annotations

import numpy as np

#: The four corruption types that form the experimental cells.
NAMES: tuple[str, ...] = ("gaussian_noise", "defocus_blur", "fog", "contrast")

_ic = None
_version = "missing"


def _shim() -> None:
    """Restore ``np.float_`` (removed in NumPy 2.0) before importing the package."""
    if not hasattr(np, "float_"):
        np.float_ = np.float64  # same alias as in numpy 1.x


def _load():
    global _ic, _version
    if _ic is None:
        _shim()
        from importlib.metadata import version

        import imagecorruptions

        _ic = imagecorruptions
        _version = version("imagecorruptions")
    return _ic


def provenance() -> dict:
    """Corruption source and version, recorded in results files."""
    ic = _load()
    return {
        "source": "imagecorruptions",
        "version": _version,
        "names": list(NAMES),
        "available": list(ic.get_corruption_names("all")),
    }


def apply(img: np.ndarray, name: str, severity: int, rng: np.random.Generator) -> np.ndarray:
    """uint8 HWC -> uint8 HWC. ``rng`` sets the package's global seed."""
    if name not in NAMES:
        raise ValueError(f"unknown corruption {name!r}; expected one of {NAMES}")
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be in 1..5, got {severity}")
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected uint8 HWC RGB, got {img.dtype} {img.shape}")
    ic = _load()
    np.random.seed(int(rng.integers(2**31 - 1)))
    return ic.corrupt(img, corruption_name=name, severity=severity)


def demo() -> None:
    prov = provenance()
    print(f"  {prov['source']} v{prov['version']}, {len(prov['available'])} available")
    assert prov["version"] == "1.1.2", f"imagecorruptions 1.1.2 is pinned, got {prov['version']}"

    x = (np.random.default_rng(0).random((224, 224, 3)) * 255).astype(np.uint8)
    for name in NAMES:
        d = []
        for s in (1, 3, 5):
            y = apply(x, name, s, np.random.default_rng(0))
            assert y.dtype == np.uint8 and y.shape == x.shape, f"{name}: {y.dtype} {y.shape}"
            d.append(float(np.abs(y.astype(int) - x.astype(int)).mean()))
        # perturbation grows with severity
        assert d[0] < d[1] < d[2], f"{name} not monotone in severity: {d}"
        # same generator state -> same bytes
        a = apply(x, name, 3, np.random.default_rng(7))
        b = apply(x, name, 3, np.random.default_rng(7))
        assert (a == b).all(), f"{name} not reproducible"
        print(f"  {name:16s} s1/s3/s5 mean|d| = {d[0]:5.1f} {d[1]:5.1f} {d[2]:5.1f}  monotone, reproducible")
    print("corruptions: ok")


if __name__ == "__main__":
    demo()
