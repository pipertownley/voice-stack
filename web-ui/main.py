import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

HERE = Path(__file__).parent

app = FastAPI(title="web-ui")


@app.get("/health")
async def health():
    return JSONResponse({"status": "ok"})


@app.get("/")
async def index():
    html = (HERE / "index.html").read_text()
    build = os.environ.get("BUILD_ID", "dev")
    html = html.replace("{{ BUILD }}", build)
    return HTMLResponse(html)


@app.get("/audio-capture-processor.js")
async def audio_capture_processor():
    return FileResponse(
        HERE / "audio-capture-processor.js",
        media_type="text/javascript",
    )


@app.get("/config")
async def config(request: Request):
    # Default to the host the browser used to reach this page, so the
    # pipeline and agent URLs work from any machine on the network.
    host = request.url.hostname
    return {
        "ws_url": os.environ.get("PIPELINE_WS_URL") or f"ws://{host}:3002/ws",
        "agent_url": os.environ.get("AGENT_URL") or f"http://{host}:3003",
    }
