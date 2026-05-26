from fastapi import APIRouter

from tts_server.api.routes.hello import router as hello_router
from tts_server.api.routes.synthesize import router as synthesize_router


def create_api_router() -> APIRouter:
    api_router = APIRouter(prefix="/api")
    api_router.include_router(hello_router)
    api_router.include_router(synthesize_router)
    return api_router
