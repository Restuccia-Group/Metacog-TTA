"""Download the datasets and check the label space and the corruption package."""

from __future__ import annotations

from ..data import corruptions as C
from ..data import labels as L
from ..data.download import ensure_all


def main() -> int:
    L.verify_indices()
    from ..data import streams as S

    print(f"ID label space Y: {len(S.DEFAULT_ID_WNIDS)} classes")
    for w in S.DEFAULT_ID_WNIDS:
        idx, name = L.IMAGENETTE[w]
        print(f"  {w}  idx {idx:4d}  {name}")
    excluded = sorted(set(L.ALL_WNIDS) - set(S.DEFAULT_ID_WNIDS))
    print(f"excluded from Y: {excluded or 'none'}")
    print("OOD: NINCO, curated to exclude ImageNet-1k class objects, so the frozen")
    print("     backbone had no supervised label for any novel class.")

    prov = C.provenance()
    print(f"\ncorruptions: {prov['source']} ({len(prov['names'])} available)")
    if prov["source"] != "imagecorruptions":
        print("  WARNING: running the local fallback. pip install imagecorruptions")

    print()
    for k, v in ensure_all().items():
        n = sum(1 for f in v.rglob("*") if f.is_file())
        print(f"  {k:<18} {v}  ({n} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
