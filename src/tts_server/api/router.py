from fastapi import APIRouter

from tts_server.api.routes.hello import router as hello_router


def create_api_router() -> APIRouter:
    api_router = APIRouter(prefix="/api")
    api_router.include_router(hello_router)
    return api_router
