import uvicorn

from fastapi import FastAPI

from tts_server.api.router import create_api_router

app = FastAPI(
    title="My Babel TTS Server",
    description="A local text-to-speech API server.",
    version="0.1.0",
)
app.include_router(create_api_router())


def run():
    """
    CLI entrypoint.
    """
    uvicorn.run(
        "tts_server.main:app", host="127.0.0.1", port=19033, reload=True
    )


if __name__ == "__main__":
    run()
