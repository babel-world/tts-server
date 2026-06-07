"""v2Pro worker smoke test: ndarray + npy extract paths.

Usage:
  uv run python test_worker.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

WORKER_ROOT = Path(__file__).resolve().parent
if str(WORKER_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT / "src"))

from v2pro.download import S2G_CKPT_PATH, is_ckpt_ready  # noqa: E402
from v2pro.extract import (  # noqa: E402
    TOKEN_MAX,
    TOKEN_MIN,
    extract_semantic_single,
    run_extract,
)

T_SSL = 100


def main() -> None:
    if not is_ckpt_ready(S2G_CKPT_PATH):
        print(f"SKIP: checkpoint not found at {S2G_CKPT_PATH}")
        print("Run: uv run v2pro download")
        return

    rng = np.random.default_rng(42)
    ssl = rng.standard_normal((1, 768, T_SSL), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        inp = tmp_dir / "semantic_input.npy"
        out = tmp_dir / "semantic_output.npy"
        np.save(inp, ssl)

        run_extract(inp, out)
        file_out = np.load(out)
        mem_out = extract_semantic_single(ssl)

    assert file_out.shape == mem_out.shape
    assert np.array_equal(file_out, mem_out)
    assert file_out.dtype == np.int32
    assert file_out.ndim == 1
    assert file_out.shape == (T_SSL // 2,)
    assert file_out.min() >= TOKEN_MIN
    assert file_out.max() <= TOKEN_MAX

    print("[OK] test_worker.py passed")


if __name__ == "__main__":
    main()
