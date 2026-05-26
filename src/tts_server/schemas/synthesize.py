from pydantic import BaseModel, Field

from tts_server.config.settings import LangCode


class TtsRequestBody(BaseModel):
    lang: LangCode = Field(..., description="Target language for speech synthesis.")
    text: str = Field(..., min_length=1, description="Text content to synthesize.")