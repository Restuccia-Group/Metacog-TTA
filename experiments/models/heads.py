"""Classifier heads.

:func:`full_head` is the pretrained 1000-way ``fc``, used for dictionary fitting.
FACE's faithfulness term ``KL(softmax(F A) || softmax(F UW))`` has, to second order
in ``delta = UW - A``, Hessian ``F^T (diag(p) - p p^T) F`` of rank at most ``C - 1``;
with ``C = 1000`` it constrains all 512 feature dimensions, whereas a ``C``-way
sliced head constrains at most ``C - 1``.

:func:`fit_linear_probe` trains a linear head on frozen features, and
:func:`restricted_head` row-slices the pretrained ``fc`` to the ID classes. Both
are alternative task heads.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import env


def full_head(model: nn.Module) -> nn.Linear:
    return model.fc


def restricted_head(fc: nn.Linear, class_idx: list[int]) -> nn.Linear:
    """Row-slice the pretrained head down to ``class_idx``."""
    out = nn.Linear(fc.in_features, len(class_idx), bias=fc.bias is not None)
    with torch.no_grad():
        out.weight.copy_(fc.weight[class_idx])
        if fc.bias is not None:
            out.bias.copy_(fc.bias[class_idx])
    return out.to(env.device()).eval()


def fit_linear_probe(
    feats: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
    epochs: int = 40,
    lr: float = 1e-2,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    seed: int = 0,
    verbose: bool = False,
) -> nn.Linear:
    """Multinomial logistic regression on frozen features.

    Trained on the ``calib`` split, which is disjoint from the dictionary's ``fit``
    split and from ``test``.
    """
    g = torch.Generator().manual_seed(seed)
    dev = env.device()
    feats = feats.to(dev).float()
    labels = labels.to(dev).long()

    head = nn.Linear(feats.shape[1], n_classes).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    n = feats.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(dev)
        tot = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(feats[idx]), labels[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * idx.numel()
        if verbose and (ep + 1) % 10 == 0:
            print(f"  probe epoch {ep + 1:3d}  loss {tot / n:.4f}")
    return head.eval()


@torch.no_grad()
def accuracy(head: nn.Linear, feats: torch.Tensor, labels: torch.Tensor) -> float:
    dev = env.device()
    pred = head(feats.to(dev).float()).argmax(-1).cpu()
    return (pred == labels.cpu()).float().mean().item()
