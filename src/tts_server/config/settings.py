from typing import Final, Literal

type LangCode = Literal["zh", "en", "ja"]

LANG_NAMES: Final[dict[LangCode, str]] = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
}

VOICE_MAP: Final[dict[LangCode, str]] = {
    "zh": "zh-CN-XiaoxiaoNeural",
    "en": "en-US-AriaNeural",
    "ja": "ja-JP-NanamiNeural",
}