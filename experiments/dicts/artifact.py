"""The frozen-dictionary artifact.

A dictionary is ``W in R^{k x d}`` (``V_s`` in the paper), fit once on clean source
activations and kept fixed during adaptation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch

from ..common.paths import dicts_root

Kind = Literal["face", "nmf", "craft", "pca", "random", "randfeat", "sae"]


@dataclass
class DictArtifact:
    W: torch.Tensor  # [k, d]
    kind: Kind
    rank: int
    #: KL weight; None for dictionaries with no output term at all
    lam: float | None = None
    seed: int = 0
    tap: str = "layer4"
    #: Tag of the ID label space the dictionary was fit on (``stage_common.label_space_tag``).
    #: Part of :attr:`name`, so full and LOO runs get separate files.
    label_space: str = "y9"
    #: fraction of clean-source activation energy captured, under the coder named
    #: in ``meta['ev_coder']``
    ev_clean: float | None = None
    #: reconstruction fidelity on clean ID: acc(h(UW)) vs acc(h(Z)), KL(h(Z)||h(UW))
    fidelity: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    #: SAE only: the amortized encoder (``W_enc``, ``b_enc``, ``b_dec``, ``kind``, ``k``),
    #: used in place of NNLS coding
    encoder: dict | None = None

    @property
    def name(self) -> str:
        lam = "" if self.lam is None else f"-lam{self.lam:g}"
        variant = ""
        if self.kind == "sae":
            variant = f"-{self.meta.get('sae_kind', '?')}"
        return f"{self.kind}{variant}{lam}-k{self.rank}-s{self.seed}-{self.tap}-{self.label_space}"

    def path(self) -> Path:
        return dicts_root() / f"{self.name}.pt"

    def save(self) -> Path:
        p = self.path()
        torch.save(
            {
                "W": self.W.cpu(),
                "kind": self.kind,
                "rank": self.rank,
                "lam": self.lam,
                "seed": self.seed,
                "tap": self.tap,
                "label_space": self.label_space,
                "ev_clean": self.ev_clean,
                "fidelity": json.dumps(self.fidelity),
                "meta": json.dumps(self.meta, default=str),
                "encoder": None if self.encoder is None else {k: v for k, v in self.encoder.items()},
            },
            p,
        )
        return p

    @staticmethod
    def load(p: Path) -> "DictArtifact":
        d = torch.load(p, map_location="cpu", weights_only=False)
        return DictArtifact(
            W=d["W"],
            kind=d["kind"],
            rank=d["rank"],
            lam=d["lam"],
            seed=d["seed"],
            tap=d["tap"],
            label_space=d.get("label_space", "y9"),
            ev_clean=d["ev_clean"],
            fidelity=json.loads(d["fidelity"]),
            meta=json.loads(d["meta"]),
            encoder=d.get("encoder"),
        )
