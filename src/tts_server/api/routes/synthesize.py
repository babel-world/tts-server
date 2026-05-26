from fastapi import APIRouter
from fastapi.responses import Response

from tts_server.schemas.synthesize import TtsRequestBody
from tts_server.services.synthesize import synthesize_service

router = APIRouter(prefix="/synthesize", tags=["synthesize"])


@router.post(
    "",
    response_class=Response,
    responses={
        200: {
            "content": {"audio/mpeg": {}},
            "description": "Return the generated MP3 audio file.",
        }
    },
)
async def synthesize(body: TtsRequestBody) -> Response:
    audio_bytes = await synthesize_service(body.lang, body.text)
    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={"Content-Disposition": "attachment; filename=output.mp3"},
    )
