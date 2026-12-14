"""Label spaces and their ImageNet-1k class indices.

The ID label space ``Y`` is all ten Imagenette classes. The dictionary's
faithfulness term uses the pretrained 1000-way ``fc``, so :func:`verify_indices`
checks every index against torchvision's category list.
"""

from __future__ import annotations

#: wnid -> (ImageNet-1k class index, human-readable name)
IMAGENETTE: dict[str, tuple[int, str]] = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "English springer"),
    "n02979186": (482, "cassette player"),
    "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "French horn"),
    "n03417042": (569, "garbage truck"),
    "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"),
    "n03888257": (701, "parachute"),
}

IMAGEWOOF: dict[str, tuple[int, str]] = {
    "n02086240": (155, "Shih-Tzu"),
    "n02087394": (159, "Rhodesian ridgeback"),
    "n02088364": (162, "beagle"),
    "n02089973": (167, "English foxhound"),
    "n02093754": (182, "Border terrier"),
    "n02096294": (193, "Australian terrier"),
    "n02099601": (207, "golden retriever"),
    "n02105641": (229, "Old English sheepdog"),
    "n02111889": (258, "Samoyed"),
    "n02115641": (273, "dingo"),
}

#: English springer, left out of the nine-class label space used with Imagewoof as OOD.
EXCLUDED_WNID = "n02102040"

#: Sorted wnid order defines dense label indices, the per-class rng stream in
#: ``streams.split_files`` and the LOO folds.
ALL_WNIDS: list[str] = sorted(IMAGENETTE)
#: ID label space: all ten Imagenette classes.
IMAGENETTE_WNIDS_10: list[str] = list(ALL_WNIDS)
#: Nine-class label space without English springer.
IMAGENETTE_WNIDS_9: list[str] = [w for w in ALL_WNIDS if w != EXCLUDED_WNID]
IMAGEWOOF_WNIDS: list[str] = sorted(IMAGEWOOF)

#: Ordinal semantic distance from English springer, 0 = nearest, fixed a priori.
#: Per-breed AUROC should be roughly monotone in it.
IMAGEWOOF_NEARNESS_TO_SPRINGER: dict[str, int] = {
    "n02099601": 0,  # golden retriever (sporting dog)
    "n02089973": 1,  # English foxhound
    "n02088364": 2,  # beagle
    "n02087394": 3,  # Rhodesian ridgeback
    "n02105641": 4,  # Old English sheepdog
    "n02093754": 5,  # Border terrier
    "n02096294": 6,  # Australian terrier
    "n02086240": 7,  # Shih-Tzu (toy breed)
    "n02111889": 8,  # Samoyed (spitz)
    "n02115641": 9,  # dingo (wild dog)
}


def imagenette_class_indices(wnids: list[str] | None = None) -> list[int]:
    """ImageNet-1k indices of the ID classes, ascending.  Defaults to all ten."""
    return sorted(IMAGENETTE[w][0] for w in (wnids or IMAGENETTE_WNIDS_10))


def imagewoof_class_indices() -> list[int]:
    return sorted(IMAGEWOOF[w][0] for w in IMAGEWOOF_WNIDS)


def loo_split(fold: int, wnids: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Split the ID classes into ``(fit, held_out)`` for leave-out-classes mode.

    Under ``--loo-mode`` the held-out classes form the ``ood_loo`` arm and ``Y`` is
    restricted to the fit classes in every arm. With ten classes the two folds are
    5 + 5 and each class is held out exactly once.
    """
    if fold not in (0, 1):
        raise ValueError(f"loo fold must be 0 or 1, got {fold}")
    w = list(wnids or IMAGENETTE_WNIDS_10)
    # Fit half rounds up: 5 / 5 at ten classes, 5 / 4 at nine.
    half = (len(w) + 1) // 2
    off = (half * fold) % len(w)
    rot = w[off:] + w[:off]
    return sorted(rot[:half]), sorted(rot[half:])


def verify_indices() -> None:
    """Check every wnid -> ImageNet-1k index against torchvision's category list.

    Offline: the names come from the weights metadata.
    """
    from torchvision.models import ResNet34_Weights

    cats = ResNet34_Weights.IMAGENET1K_V1.meta["categories"]
    for table, label in ((IMAGENETTE, "imagenette"), (IMAGEWOOF, "imagewoof")):
        for wnid, (idx, name) in table.items():
            if cats[idx] != name:
                raise AssertionError(
                    f"{label} {wnid}: ImageNet-1k[{idx}] is {cats[idx]!r}, not {name!r}"
                )
    assert len(IMAGENETTE) == 10 and len(IMAGEWOOF) == 10
    assert len(IMAGENETTE_WNIDS_10) == 10
    assert EXCLUDED_WNID in IMAGENETTE and len(IMAGENETTE_WNIDS_9) == 9
    assert not set(IMAGENETTE) & set(IMAGEWOOF), "ID and OOD label spaces overlap"
    assert set(IMAGEWOOF_NEARNESS_TO_SPRINGER) == set(IMAGEWOOF_WNIDS)
    assert sorted(IMAGEWOOF_NEARNESS_TO_SPRINGER.values()) == list(range(10))


def demo() -> None:
    verify_indices()
    assert imagenette_class_indices() == [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]
    assert imagenette_class_indices(IMAGENETTE_WNIDS_9) == [
        0, 482, 491, 497, 566, 569, 571, 574, 701]
    assert len(imagewoof_class_indices()) == 10

    for space in (IMAGENETTE_WNIDS_10, IMAGENETTE_WNIDS_9):
        n_fit = (len(space) + 1) // 2
        for f in (0, 1):
            fit, held = loo_split(f, space)
            assert len(fit) == n_fit and len(held) == len(space) - n_fit, (space, f, fit, held)
            assert not set(fit) & set(held)
            assert set(fit) | set(held) == set(space)
    # nine-class fold 0
    assert loo_split(0, IMAGENETTE_WNIDS_9) == (IMAGENETTE_WNIDS_9[:5], IMAGENETTE_WNIDS_9[5:])
    # at ten classes the two folds partition, so every class is held out exactly once
    assert set(loo_split(0)[1]) | set(loo_split(1)[1]) == set(IMAGENETTE_WNIDS_10)
    assert not set(loo_split(0)[1]) & set(loo_split(1)[1])
    print("labels: ok (20 indices verified against torchvision)")


if __name__ == "__main__":
    demo()
