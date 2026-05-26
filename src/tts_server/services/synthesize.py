from tts_server.config.settings import LangCode


async def synthesize_speech(lang: LangCode, text: str) -> bytes:
    """
    Synthesize text into MP3 audio bytes using edge-tts.
    """
    raise NotImplementedError
