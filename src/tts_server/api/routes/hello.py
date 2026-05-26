from fastapi import APIRouter

router = APIRouter(prefix="/hello", tags=["hello"])


@router.get("")
async def hello():
    return {"message": "Hello, World!"}
