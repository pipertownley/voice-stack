import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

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


@app.get("/config")
async def config():
    return {
        "ws_url": os.environ.get("PIPELINE_WS_URL", "ws://localhost:3002/ws"),
        "agent_url": os.environ.get("AGENT_URL", "http://localhost:3003"),
    }
