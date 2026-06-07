# -----------------------------------------------------------------------------
# VENDORED — local Semantic worker (frozen)
#
# Snapshot source:
#   GPT-SoVITS/GPT_SoVITS/f5_tts/model/__init__.py
# Upstream:
#   GPT-SoVITS — https://github.com/RVC-Boss/GPT-SoVITS
# GPT-SoVITS usage:
#   3-get-semantic.py → SynthesizerTrn.extract_latent()
#
# Do not edit. Numerical parity with GPT-SoVITS v2Pro semantic pipeline is required.
# Snapshot: 2026-06-07
# -----------------------------------------------------------------------------

# from f5_tts.model.cfm import CFM
#
# from f5_tts.model.backbones.unett import UNetT
from GPT_SoVITS.f5_tts.model.backbones.dit import DiT
# from f5_tts.model.backbones.dit import DiTNoCond
# from f5_tts.model.backbones.dit import DiTNoCondNoT
# from f5_tts.model.backbones.mmdit import MMDiT

# from f5_tts.model.trainer import Trainer


# __all__ = ["CFM", "UNetT", "DiT", "MMDiT", "Trainer"]
# __all__ = ["CFM", "UNetT", "DiTNoCond","DiT", "MMDiT"]
