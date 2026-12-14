"""Frozen ImageNet ResNet-34 backbone (torchvision) and activation taps.

The default tap is layer4 with ``model.fc`` as the head, the same split FACE uses;
layer3 is also available.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torchvision

from ..common import env

TAP_DIMS = {"layer4": 512, "layer3": 256}


@dataclass
class Taps:
    g: nn.Module
    #: logits from a 4-D feature map [N,C,H,W] (GAP then head)
    h_from_map: Callable[[torch.Tensor], torch.Tensor] | None
    #: logits from a pooled feature vector [N,C] (FACE's ``h_2d``)
    h_from_vec: Callable[[torch.Tensor], torch.Tensor] | None
    dim: int
    tap: str


def build(
    name: str = "resnet34",
    tap: str = "layer4",
    head: nn.Module | None = None,
) -> tuple[nn.Module, Taps]:
    """Frozen backbone plus taps.

    ``head`` replaces ``model.fc`` in ``h_from_vec``/``h_from_map`` only; the model
    is left unchanged. The default is the 1000-way ``fc`` used for dictionary fitting.
    """
    if name != "resnet34":
        weights = "IMAGENET1K_V1"
        model = getattr(torchvision.models, name)(weights=weights)
    else:
        model = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)

    model = model.eval().to(env.device())
    for p in model.parameters():
        p.requires_grad_(False)

    if tap == "layer4":
        g = nn.Sequential(*list(model.children())[:-2])
    elif tap == "layer3":
        g = nn.Sequential(*list(model.children())[:-3])
    else:
        raise ValueError(f"unsupported tap {tap!r}; expected one of {sorted(TAP_DIMS)}")

    dim = TAP_DIMS[tap]
    fc = head if head is not None else model.fc

    if dim == fc.in_features:
        h_from_vec = lambda z: fc(z)  # noqa: E731
        h_from_map = lambda zmap: fc(torch.mean(zmap, dim=(2, 3)))  # noqa: E731
    else:
        # No head on this feature width (e.g. layer3, 256-d), so only lambda=0
        # dictionaries apply.
        h_from_vec = None
        h_from_map = None

    return model, Taps(g=g.eval(), h_from_map=h_from_map, h_from_vec=h_from_vec, dim=dim, tap=tap)


@torch.no_grad()
def spatial_and_gap(g: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the 4-D feature map and its global-average-pooled vector."""
    zmap = g(x)
    if zmap.dim() != 4:
        raise RuntimeError(
            f"tap produced a {zmap.dim()}-D activation; the GAP pipeline (and FACE's "
            "compute_activations) assumes 4-D [N,C,H,W]"
        )
    return zmap, torch.mean(zmap, dim=(2, 3))
