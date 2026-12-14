"""Minimal Tent (Wang et al., 2021): entropy minimisation over BN affine parameters.

A gate restricts the loss to admitted samples. The loss is the mean over admitted
samples, so the gradient scale does not depend on how many a gate admits. The entropy
objective comes from the same forward pass that the gate scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import env


def configure_bn(model: nn.Module, mode: str = "affine") -> tuple[nn.Module, list[nn.Parameter]]:
    """Freeze everything except the chosen BN parameters.

    ``affine``        adapt BN weight/bias, use batch statistics (standard Tent)
    ``affine+stats``  as above but also keep running statistics updating
    ``all``           adapt every parameter (CoTTA/MEMO-style; much less stable)
    """
    model.train() if mode != "eval" else model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    params: list[nn.Parameter] = []
    if mode == "all":
        for p in model.parameters():
            p.requires_grad_(True)
            params.append(p)
        return model, params

    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if mode == "eval":
                # Pretrained reference: BN uses its stored running statistics.
                m.eval()
                continue
            m.train()
            if mode == "affine":
                # use batch statistics, do not accumulate running stats
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
            if m.weight is not None:
                m.weight.requires_grad_(True)
                params.append(m.weight)
            if m.bias is not None:
                m.bias.requires_grad_(True)
                params.append(m.bias)
        else:
            m.eval()
    return model, params


def snapshot(model: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def restore(model: nn.Module, snap: dict) -> None:
    model.load_state_dict(snap, strict=True)


@dataclass
class StepOut:
    loss: float
    n_admitted: int
    stepped: bool
    logits: torch.Tensor
    z: torch.Tensor


def forward_with_features(model: nn.Module, g: nn.Module, head: nn.Module, x: torch.Tensor) -> tuple:
    """One forward pass giving both the monitored features and the task logits.

    ``g`` shares modules with ``model``, so the BN parameters being adapted are the
    ones producing ``z``.
    """
    if env.channels_last():
        x = x.contiguous(memory_format=torch.channels_last)
    # Autocast covers the conv stack only. The head, entropy and NNLS code run in fp32,
    # since nn.Linear under autocast returns bf16 whatever its input dtype.
    with env.adapt_autocast():
        zmap = g(x)
        z = torch.mean(zmap, dim=(2, 3))
    z = z.float()
    return z, head(z)


def entropy_update(
    opt: torch.optim.Optimizer,
    logits: torch.Tensor,
    z: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    min_admitted: int = 1,
) -> StepOut:
    """The loss/backward/step half of a Tent step, on already-computed logits.

    Lets a caller update from the grad-enabled forward that gated the batch. The full
    batch is forwarded and the loss is masked, so BN batch statistics are the same
    whatever the gate admits.
    """
    if weights is not None:
        # Soft gating: each sample contributes in proportion to its admission
        # weight, normalised by sum(w) like the hard gate's mean over admitted.
        w = weights.to(logits.device).float()
        tot = float(w.sum())
        if tot < 1e-8:
            return StepOut(float("nan"), 0, False, logits.detach(), z.detach())
        logp = F.log_softmax(logits, dim=-1)
        ent = -(logp.exp() * logp).sum(-1)
        loss = (w * ent).sum() / w.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return StepOut(float(loss.item()), int(round(tot)), True, logits.detach(), z.detach())

    if mask is None:
        mask = torch.ones(logits.shape[0], dtype=torch.bool, device=logits.device)
    mask = mask.to(logits.device)
    n_adm = int(mask.sum().item())
    if n_adm < min_admitted:
        return StepOut(float("nan"), n_adm, False, logits.detach(), z.detach())

    logp = F.log_softmax(logits[mask], dim=-1)
    ent = -(logp.exp() * logp).sum(-1)
    loss = ent.mean()  # mean over admitted samples

    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return StepOut(float(loss.item()), n_adm, True, logits.detach(), z.detach())


def tent_step(
    model: nn.Module,
    g: nn.Module,
    head: nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    min_admitted: int = 1,
) -> StepOut:
    """One entropy-minimization step on the admitted subset."""
    x = x.to(env.device(), non_blocking=True)
    z, logits = forward_with_features(model, g, head, x)
    return entropy_update(opt, logits, z, mask=mask, min_admitted=min_admitted)


