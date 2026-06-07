"""Semantic token extraction: ssl (1,768,T) -> semantic (T_sem,) int32."""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from v2pro import download

TOKEN_MIN = 0
TOKEN_MAX = 1023

_PACKAGE_DIR = Path(__file__).resolve().parent

_runtime_lock = threading.Lock()
_runtime: SemanticRuntime | None = None
_model_load_count = 0


@dataclass
class SemanticRuntime:
    """Cached SynthesizerTrn model and inference settings."""

    ckpt_path: Path
    config_path: Path
    device: torch.device
    use_fp16: bool
    model: torch.nn.Module


def ensure_vendor_paths() -> None:
    """Dual sys.path injection for GPT-SoVITS import compatibility."""
    for path in (download.VENDOR_ROOT, download.GPT_SOVITS_ROOT):
        entry = str(path)
        if entry not in sys.path:
            sys.path.insert(0, entry)


def detect_version(ckpt_path: Path) -> str:
    """Match GPT-SoVITS prepare_datasets/3-get-semantic.py ckpt size branches."""
    size = ckpt_path.stat().st_size
    if size < 82978 * 1024:
        return "v1"
    if size < 100 * 1024 * 1024:
        return "v2"
    if size < 103520 * 1024:
        return "v1"
    if size < 700 * 1024 * 1024:
        return "v2"
    return "v3"


def resolve_device() -> tuple[torch.device, bool]:
    """Return (device, use_fp16). FP16 enabled only on CUDA."""
    if torch.cuda.is_available():
        return torch.device("cuda"), True
    return torch.device("cpu"), False


def _load_model(
    ckpt_path: Path,
    config_path: Path,
    device: torch.device,
    use_fp16: bool,
) -> torch.nn.Module:
    global _model_load_count

    ensure_vendor_paths()
    import utils  # noqa: WPS433
    from module.models import SynthesizerTrn  # noqa: WPS433

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")

    hps = utils.get_hparams_from_file(str(config_path))
    version = detect_version(ckpt_path)
    model = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        version=version,
        **hps.model,
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)["weight"]
    model.load_state_dict(state, strict=False)
    model.eval()

    if use_fp16:
        model = model.half()
    _model_load_count += 1
    return model.to(device)


def get_runtime() -> SemanticRuntime:
    """Return cached runtime; reload when ckpt path or device changes."""
    global _runtime

    ckpt_path, _source = download.ensure_ckpt_path()
    config_path = download.S2G_CONFIG_PATH.resolve()
    device, use_fp16 = resolve_device()

    with _runtime_lock:
        if (
            _runtime is not None
            and _runtime.ckpt_path == ckpt_path
            and _runtime.config_path == config_path
            and _runtime.device == device
            and _runtime.use_fp16 == use_fp16
        ):
            return _runtime

        model = _load_model(ckpt_path, config_path, device, use_fp16)
        _runtime = SemanticRuntime(
            ckpt_path=ckpt_path,
            config_path=config_path,
            device=device,
            use_fp16=use_fp16,
            model=model,
        )
        return _runtime


def get_model_load_count() -> int:
    """Number of times the model weights were loaded (for tests)."""
    return _model_load_count


def normalize_ssl(arr: np.ndarray) -> np.ndarray:
    """Accept (1, 768, T); return float32 (1, 768, T)."""
    ssl = np.asarray(arr, dtype=np.float32)
    if ssl.ndim != 3 or ssl.shape[0] != 1 or ssl.shape[1] != 768:
        raise ValueError(f"Expected ssl shape (1, 768, T), got {ssl.shape}")
    return ssl


def extract_semantic_single(ssl_np: np.ndarray) -> np.ndarray:
    """Extract discrete semantic tokens; output (T_sem,) int32 in [0, 1023]."""
    ssl = normalize_ssl(ssl_np)
    runtime = get_runtime()

    ssl_t = torch.from_numpy(ssl).to(runtime.device)
    if runtime.use_fp16:
        ssl_t = ssl_t.half()

    with torch.no_grad():
        codes = runtime.model.extract_latent(ssl_t)

    semantic = codes[0, 0, :].detach().cpu().numpy().astype(np.int32)
    if semantic.ndim != 1:
        raise ValueError(f"Expected 1-D semantic output, got shape {semantic.shape}")
    if semantic.size == 0:
        raise ValueError("Empty semantic output")
    if semantic.min() < TOKEN_MIN or semantic.max() > TOKEN_MAX:
        raise ValueError(
            f"Semantic tokens out of range [{TOKEN_MIN}, {TOKEN_MAX}]: "
            f"min={semantic.min()}, max={semantic.max()}"
        )
    return semantic


def load_semantic_input_npy(input_path: Path) -> np.ndarray:
    """Load semantic input from .npy; return (1, 768, T) float32."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    ssl = np.load(input_path)
    if not isinstance(ssl, np.ndarray):
        raise TypeError(f"Expected np.ndarray in {input_path}, got {type(ssl)!r}")

    try:
        return normalize_ssl(ssl)
    except ValueError as exc:
        raise ValueError(f"{exc} in {input_path}") from exc


def run_extract(input_path: Path, output_path: Path) -> Path:
    """CLI/test helper: semantic_input.npy -> semantic_output.npy (T_sem,) int32."""
    ssl = load_semantic_input_npy(input_path)
    semantic = extract_semantic_single(ssl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, semantic)
    return output_path
