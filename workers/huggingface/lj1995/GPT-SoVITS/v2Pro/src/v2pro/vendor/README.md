# vendor/ — GPT-SoVITS vendored snapshot

Vendored minimal subtree from [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) for **Semantic Token extraction** (`SynthesizerTrn.extract_latent`).

## Layout

```text
vendor/
  GPT_SoVITS/
    module/       # SynthesizerTrn + VQ chain
    f5_tts/       # import side-effect (models.py top-level DiT import)
    text/         # symbols.py, symbols2.py only
    configs/      # s2v2Pro.json (frozen contract)
    utils.py      # get_hparams_from_file + HParams
```

## Weights (not in vendor)

Pretrained SoVITS-G weights live outside vendor:

```text
.models/v2Pro/s2Gv2Pro.pth
```

Download: `uv run v2pro download`

## sys.path (dual injection)

Author code uses two import styles; both paths are required at runtime (see `v2pro/extract.py`):

```python
VENDOR_ROOT = .../src/v2pro/vendor
GPT_SOVITS_ROOT = VENDOR_ROOT / "GPT_SoVITS"
sys.path.insert(0, str(VENDOR_ROOT))           # GPT_SoVITS.f5_tts.* absolute imports
sys.path.insert(0, str(GPT_SOVITS_ROOT))       # module, text, utils
```

## Frozen policy

- All files under `GPT_SoVITS/` carry a `VENDORED — frozen` header where applicable.
- **Do not edit** vendored code; fix issues in `src/v2pro/` glue only.
- Snapshot source: `26-semantic` PoC, 2026-06-07.
