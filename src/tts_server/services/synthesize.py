from io import BytesIO

import edge_tts

from tts_server.config.settings import VOICE_MAP, LangCode


async def synthesize_service(lang: LangCode, text: str) -> bytes:
    """Synthesize text into MP3 audio bytes using edge-tts."""
    voice = VOICE_MAP[lang]
    buf = BytesIO()
    communicate = edge_tts.Communicate(text, voice)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()
