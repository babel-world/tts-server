from pydantic import BaseModel, ConfigDict, Field

from tts_server.config.settings import LangCode


class TtsRequestBody(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "lang": "zh",
                "text": "你好，欢迎使用语音服务",
            }
        }
    )

    lang: LangCode = Field(..., description="Target language for speech synthesis.")
    text: str = Field(..., min_length=1, description="Text content to synthesize.")