# workers/

Worker 子进程架构完全依赖 [asr-server](https://github.com/MatsubaraSoda/my-babel/tree/main/asr-server) 的 `workers/` 设计，暂不抽离公共包。架构变更请先在 [asr-server](https://github.com/MatsubaraSoda/my-babel/tree/main/asr-server) 落地，再同步到本仓库。

## Frozen 文件

以下文件自 [asr-server](https://github.com/MatsubaraSoda/my-babel/tree/main/asr-server) 照抄，**不应在本仓库修改**：

| 文件 | 说明 |
|------|------|
| `run_worker.py` | registry 解析 + `uv run` dispatch |

需要调整 dispatch 逻辑时，请改 [asr-server](https://github.com/MatsubaraSoda/my-babel/tree/main/asr-server) 后整文件同步。

## 新增 Worker

1. 在 `registry.toml` 注册 `path`（相对 `workers/`）与 `cli`（`pyproject.toml` 中的 script 名）。
2. 在对应路径下创建独立 `pyproject.toml` 子项目（独立 Python 版本与 ML 依赖）。

## 调度用法

```powershell
uv run python workers/run_worker.py <alias> download
uv run python workers/run_worker.py <alias> extract --input in.npy --output out.npy
uv run python workers/run_worker.py <alias> serve
```

示例：

```powershell
uv run python workers/run_worker.py v2pro download
```
