"""Monitor bank for the {ID, OOD} x {clean, corrupted} factorial at matched severity.

``auroc_semantic``   = AUROC(ID_corrupted vs OOD_corrupted)
``auroc_corruption`` = AUROC(ID_clean vs ID_corrupted)

A competence monitor should score high on the first and low on the second.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

from ..common import env
from ..dicts.artifact import DictArtifact
from ..monitors import baselines as B
from ..monitors import residual as Rz


@dataclass
class MonitorBank:
    """Every monitor, built once and applied to every arm.

    Logit monitors are computed for the 1000-way ``fc``, the linear probe and the
    sliced head; residual monitors for every dictionary and coder.
    """

    fc_1000: torch.nn.Linear
    head_probe: torch.nn.Linear
    head_sliced: torch.nn.Linear
    class_idx: list[int]
    dicts: Sequence[DictArtifact]
    coders: Sequence[str] = ("nnls", "pinv")
    vim: B.ViM | None = None
    #: [C, d] L2-normalised class-mean source features (OWTTT Eq. 1).
    protos: torch.Tensor | None = None
    _names: list[str] = field(default_factory=list)

    def fit_reference(self, Z_fit: torch.Tensor, principal_dim: int = 256,
                      y_fit: torch.Tensor | None = None) -> "MonitorBank":
        """Fit the parts of the bank that need clean source data (ViM, prototypes)."""
        dev = env.device()
        self.vim = B.ViM(principal_dim=principal_dim).fit(Z_fit.to(dev).float(), self.fc_1000)
        if y_fit is not None:
            Z = Z_fit.to(dev).float()
            y = y_fit.to(dev)
            P = torch.stack([Z[y == c].mean(0) for c in sorted(int(c) for c in y.unique())])
            self.protos = torch.nn.functional.normalize(P, dim=1)
        return self

    @torch.no_grad()
    def scores(self, Z: torch.Tensor, logits1000: torch.Tensor) -> dict[str, torch.Tensor]:
        dev = env.device()
        Z = Z.to(dev).float()
        lg1000 = logits1000.to(dev).float()
        out: dict[str, torch.Tensor] = {}

        # Head keys carry the head's output width.
        n_probe = self.head_probe.out_features
        n_sliced = self.head_sliced.out_features
        heads = {
            "h1000": lg1000,
            f"probe{n_probe}": self.head_probe(Z),
            f"sliced{n_sliced}": self.head_sliced(Z),
        }
        for hname, lg in heads.items():
            for mname, fn in B.LOGIT_MONITORS.items():
                out[f"{mname}|{hname}"] = fn(lg).detach().cpu()

        if self.vim is not None:
            out["vim|h1000"] = self.vim.score(Z, lg1000).detach().cpu()

        if self.protos is not None:
            # OWTTT Eq. 2: os = 1 - max_k cos(f(x), p_k), higher = more OOD.
            zn = torch.nn.functional.normalize(Z, dim=1)
            out["proto|source"] = (
                1.0 - (zn @ self.protos.to(zn.device).T).max(dim=1).values).detach().cpu()

        for art in self.dicts:
            for coder in self.coders:
                for k, v in Rz.residual_scores(Z, art, coder=coder).items():
                    out[f"{art.name}|{coder}|{k}"] = v
        self._names = sorted(out)
        return out

    @property
    def names(self) -> list[str]:
        return list(self._names)
