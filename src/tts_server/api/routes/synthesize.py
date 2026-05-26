from fastapi import APIRouter
from fastapi.responses import Response

from tts_server.schemas.synthesize import TtsRequestBody
from tts_server.services.synthesize import synthesize_speech

router = APIRouter(prefix="/synthesize", tags=["synthesize"])


@router.post("", response_class=Response)
async def synthesize(body: TtsRequestBody) -> Response:
    audio_bytes = await synthesize_speech(body.lang, body.text)
    return Response(content=audio_bytes, media_type="audio/mpeg")
