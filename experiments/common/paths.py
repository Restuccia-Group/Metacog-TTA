"""Filesystem layout.

Roots can be redirected with ``WTTA_DATA_ROOT``, ``WTTA_CACHE_ROOT`` and
``WTTA_RESULTS_ROOT``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

EXPERIMENTS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EXPERIMENTS_ROOT.parent

THIRD_PARTY_ROOT = REPO_ROOT / "third_party"

# FACE (Bhusal et al. 2025) is fetched by `python reproduce.py setup`, pinned to this commit.
FACE_REPO = "https://github.com/dipkamal/FACE"
FACE_COMMIT = "90ebc46d26126882198903290c4ab1485594ee16"
FACE_ROOT = THIRD_PARTY_ROOT / "FACE" / "FACE"


def _root(env_var: str, default: Path) -> Path:
    p = Path(os.environ.get(env_var, default))
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_root() -> Path:
    return _root("WTTA_DATA_ROOT", REPO_ROOT / "data")


def cache_root() -> Path:
    return _root("WTTA_CACHE_ROOT", REPO_ROOT / "cache")


def results_root() -> Path:
    return _root("WTTA_RESULTS_ROOT", REPO_ROOT / "results")


def dicts_root() -> Path:
    p = cache_root() / "dicts"
    p.mkdir(parents=True, exist_ok=True)
    return p


def acts_root() -> Path:
    p = cache_root() / "activations"
    p.mkdir(parents=True, exist_ok=True)
    return p


def add_face_to_syspath() -> None:
    """Put the FACE source directory on ``sys.path``.

    ``nmfkl.py`` uses the flat import ``from utility import *``, so the directory
    itself must be importable.
    """
    if not (FACE_ROOT / "nmfkl.py").exists():
        raise FileNotFoundError(
            f"FACE not found at {FACE_ROOT}. Run `python reproduce.py setup` first.")
    p = str(FACE_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)
