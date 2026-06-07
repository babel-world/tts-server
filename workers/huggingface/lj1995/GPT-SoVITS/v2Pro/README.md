# GPT-SoVITS v2Pro Worker

Semantic token extraction via `SynthesizerTrn.extract_latent` ([lj1995/GPT-SoVITS v2Pro/s2Gv2Pro.pth](https://huggingface.co/lj1995/GPT-SoVITS/blob/main/v2Pro/s2Gv2Pro.pth)).

## 模型级 IO 契约

| | Shape | Dtype |
|---|--------|-------|
| 输入 ssl | `(1, 768, T)` | float32 |
| 输出 semantic | `(T_sem,)`，`T_sem = T/2` | int32，token ∈ `[0, 1023]` |

调用方须先将 HuBERT 输出 `(1, T, 768)` 转置为 `(1, 768, T)`；本 worker **不做** transpose。

## 命令

```powershell
cd workers/huggingface/lj1995/GPT-SoVITS/v2Pro
uv sync
```

```powershell
uv run v2pro download
uv run v2pro extract --input in.npy --output out.npy
uv run v2pro serve
uv run python test_worker.py
uv run python test_serve_protocol.py
```

亦可通过 workers 根层 dispatch：

```powershell
uv run python workers/run_worker.py v2pro download
uv run python workers/run_worker.py v2pro extract --input in.npy --output out.npy
```

## 权重路径

```text
.models/v2Pro/s2Gv2Pro.pth
```

HF 来源由目录 `huggingface/lj1995/GPT-SoVITS/v2Pro` 表达，`.models` 内不再重复 huggingface 层级。

## vendor

`src/v2pro/vendor/GPT_SoVITS/` 为 frozen 上游快照，见 `src/v2pro/vendor/README.md`。
