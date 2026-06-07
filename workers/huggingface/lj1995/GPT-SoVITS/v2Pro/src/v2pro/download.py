"""Resolve and download GPT-SoVITS v2Pro s2Gv2Pro.pth weights."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

from huggingface_hub import hf_hub_download

HF_REPO_ID = "lj1995/GPT-SoVITS"
HF_CKPT_FILE = "v2Pro/s2Gv2Pro.pth"
HF_TOKEN_ENV = "HF_TOKEN"
_MIN_CKPT_BYTES = 1_000_000

_PACKAGE_DIR = Path(__file__).resolve().parent
WORKER_ROOT = _PACKAGE_DIR.parents[1]
VENDOR_ROOT = _PACKAGE_DIR / "vendor"
GPT_SOVITS_ROOT = VENDOR_ROOT / "GPT_SoVITS"
S2G_CONFIG_PATH = GPT_SOVITS_ROOT / "configs" / "s2v2Pro.json"
S2G_MODEL_DIR = WORKER_ROOT / ".models" / "v2Pro"
S2G_CKPT_PATH = S2G_MODEL_DIR / "s2Gv2Pro.pth"
MODELS_ROOT = WORKER_ROOT / ".models"

_MODEL_RESOLUTION_LOCK = threading.Lock()


def hf_token() -> str | None:
    """Return HF_TOKEN from the environment, or None when unset/empty."""
    return os.getenv(HF_TOKEN_ENV, "") or None


def is_ckpt_ready(path: Path) -> bool:
    """True when checkpoint file exists and is non-trivial size."""
    return path.is_file() and path.stat().st_size >= _MIN_CKPT_BYTES


def download_to_local() -> Path:
    """Download s2Gv2Pro.pth into .models/v2Pro/."""
    MODELS_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {HF_REPO_ID}/{HF_CKPT_FILE} -> {S2G_MODEL_DIR}", file=sys.stderr)
    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_CKPT_FILE,
        local_dir=str(MODELS_ROOT),
        token=hf_token(),
    )
    resolved = Path(path).resolve()
    if not is_ckpt_ready(S2G_CKPT_PATH):
        raise RuntimeError(
            f"Downloaded checkpoint to {resolved} but {S2G_CKPT_PATH} is missing or incomplete."
        )
    print(f"Done: {S2G_CKPT_PATH}", file=sys.stderr)
    return S2G_CKPT_PATH


def resolve_ckpt_path() -> tuple[Path, str]:
    """Resolve checkpoint path; download when missing.

    Returns:
        (resolved_path, source) where source is ``local`` or ``downloaded``.
    """
    if is_ckpt_ready(S2G_CKPT_PATH):
        print(f"Already present, skipping: {S2G_CKPT_PATH}", file=sys.stderr)
        return S2G_CKPT_PATH, "local"
    return download_to_local(), "downloaded"


def ensure_ckpt_path() -> tuple[Path, str]:
    """Thread-safe entry: resolve or download the checkpoint path."""
    with _MODEL_RESOLUTION_LOCK:
        return resolve_ckpt_path()


def run_download() -> tuple[Path, str]:
    """CLI entry: ensure checkpoint is available and return path + source."""
    return ensure_ckpt_path()
