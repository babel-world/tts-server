"""serve JSON-line protocol smoke test (requires downloaded checkpoint).

Usage:
  uv run python test_serve_protocol.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

WORKER_ROOT = Path(__file__).resolve().parent
if str(WORKER_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT / "src"))

from v2pro.download import S2G_CKPT_PATH, is_ckpt_ready  # noqa: E402

T_SSL = 100
READY_TIMEOUT_SEC = 180


def _read_ready(proc: subprocess.Popen[str]) -> dict:
    """Read stdout until a ready event JSON line appears (model load may be slow)."""
    assert proc.stdout is not None
    deadline = time.monotonic() + READY_TIMEOUT_SEC
    while time.monotonic() < deadline:
        if proc.poll() is not None and proc.returncode not in (None, 0):
            stderr = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(
                f"serve exited before ready (code={proc.returncode}): {stderr}"
            )
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.2)
            continue
        try:
            payload = json.loads(line.strip())
        except json.JSONDecodeError:
            continue
        if payload.get("event") == "ready":
            return payload
    raise TimeoutError(f"no ready event within {READY_TIMEOUT_SEC}s")


def main() -> None:
    if not is_ckpt_ready(S2G_CKPT_PATH):
        print(f"SKIP: checkpoint not found at {S2G_CKPT_PATH}")
        print("Run: uv run v2pro download")
        return

    rng = np.random.default_rng(42)
    ssl = rng.standard_normal((1, 768, T_SSL), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        inp = tmp_dir / "in.npy"
        out = tmp_dir / "out.npy"
        np.save(inp, ssl)

        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            ["uv", "run", "v2pro", "serve"],
            cwd=WORKER_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdin and proc.stdout

        ready = _read_ready(proc)
        assert ready.get("ok") is True and ready.get("event") == "ready"

        def read_json_response() -> dict:
            assert proc.stdout is not None
            deadline = time.monotonic() + READY_TIMEOUT_SEC
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if not line:
                    time.sleep(0.2)
                    continue
                try:
                    return json.loads(line.strip())
                except json.JSONDecodeError:
                    continue
            raise TimeoutError("no JSON response within timeout")

        req = json.dumps({"cmd": "extract", "input": str(inp), "output": str(out)})
        proc.stdin.write(req + "\n")
        proc.stdin.flush()
        resp = read_json_response()
        assert resp.get("ok") is True

        proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
        proc.stdin.flush()
        shutdown = read_json_response()
        assert shutdown.get("ok") is True

        proc.wait(timeout=READY_TIMEOUT_SEC)
        assert proc.returncode == 0

        result = np.load(out)
        assert result.dtype == np.int32
        assert result.ndim == 1
        assert result.shape == (T_SSL // 2,)

    print("[OK] test_serve_protocol.py passed")


if __name__ == "__main__":
    main()
