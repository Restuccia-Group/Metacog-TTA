"""Device, DataLoader and backend settings, with ``WTTA_*`` environment overrides."""

from __future__ import annotations

import contextlib
import os

import torch


def device() -> torch.device:
    """``WTTA_DEVICE`` if set, else CUDA when available, else CPU."""
    forced = os.environ.get("WTTA_DEVICE")
    if forced:
        return torch.device(forced)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_cuda() -> bool:
    return device().type == "cuda"


def num_workers() -> int:
    """DataLoader workers (``WTTA_NUM_WORKERS``, default 8). Corruptions run in the workers."""
    return int(os.environ.get("WTTA_NUM_WORKERS", "8"))


def empty_cache() -> None:
    if is_cuda():
        torch.cuda.empty_cache()


def configure_backends() -> dict:
    """Set cuDNN/TF32 backend flags and return them for the results record.

    ``WTTA_CUDNN_BENCHMARK`` (default 1): cuDNN autotuning; batch shapes are fixed.
    ``WTTA_TF32`` (default 1): TF32 for matmuls and convolutions.
    """
    if not is_cuda():
        return {"cuda": False}
    bench = os.environ.get("WTTA_CUDNN_BENCHMARK", "1") == "1"
    tf32 = os.environ.get("WTTA_TF32", "1") == "1"
    torch.backends.cudnn.benchmark = bench
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    return {"cuda": True, "cudnn_benchmark": bench, "tf32": tf32}


def channels_last() -> bool:
    """NHWC memory format for the conv stack (``WTTA_CHANNELS_LAST``, default 0)."""
    return os.environ.get("WTTA_CHANNELS_LAST", "0") == "1"


def adapt_bf16() -> bool:
    """bf16 autocast for the adaptation forward (``WTTA_ADAPT_BF16``, default 0).

    Off by default because bf16 changes the BN-affine gradients by about 29%
    relative, and the change depends on which samples each gate admits.
    """
    return os.environ.get("WTTA_ADAPT_BF16", "0") == "1"


@contextlib.contextmanager
def adapt_autocast():
    if adapt_bf16() and is_cuda():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yield
    else:
        yield
