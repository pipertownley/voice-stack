import asyncio
import os
from pathlib import Path
from urllib.parse import quote

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK, InvalidHandshake

HERE = Path(__file__).parent
AGENT_URL = os.environ.get("AGENT_URL", "http://agent:3003").rstrip("/")
PIPELINE_WS_URL = os.environ.get("PIPELINE_WS_URL", "ws://audio-pipeline:3002/ws")
WEB_UI_ORIGIN = os.environ.get("WEB_UI_ORIGIN")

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


async def fetch_profiles(path: str):
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=5) as client:
            upstream = await client.get(f"{AGENT_URL}{path}")
    except httpx.RequestError:
        return JSONResponse({"detail": "Agent profiles unavailable"}, status_code=502)
    return Response(
        upstream.content,
        status_code=upstream.status_code,
        media_type="application/json",
    )


@app.get("/api/profiles")
async def profiles():
    return await fetch_profiles("/profiles")


@app.get("/api/profiles/{profile_id}")
async def profile(profile_id: str):
    if profile_id in {".", ".."}:
        return JSONResponse({"detail": "Profile not found"}, status_code=404)
    return await fetch_profiles(f"/profiles/{quote(profile_id, safe='')}")


async def browser_to_pipeline(browser: WebSocket, pipeline):
    while True:
        message = await browser.receive()
        if message["type"] == "websocket.disconnect":
            return
        if message.get("bytes") is not None:
            await pipeline.send(message["bytes"])
        else:
            await pipeline.send(message["text"])


async def pipeline_to_browser(pipeline, browser: WebSocket):
    async for message in pipeline:
        if isinstance(message, bytes):
            await browser.send_bytes(message)
        else:
            await browser.send_text(message)


@app.websocket("/ws")
async def voice_session(browser: WebSocket):
    scheme = "https" if browser.url.scheme == "wss" else "http"
    request_origin = f"{scheme}://{browser.url.netloc}"
    if browser.headers.get("origin", "") not in {request_origin, WEB_UI_ORIGIN}:
        await browser.close(code=1008)
        return

    params = {
        key: browser.query_params[key]
        for key in ("session_id", "agent_id")
        if key in browser.query_params
    }
    pipeline_url = httpx.URL(PIPELINE_WS_URL).copy_merge_params(params)
    close_code = 1000
    try:
        async with connect(str(pipeline_url), proxy=None, open_timeout=5, close_timeout=2) as pipeline:
            await browser.accept()
            from_browser = asyncio.create_task(browser_to_pipeline(browser, pipeline))
            from_pipeline = asyncio.create_task(pipeline_to_browser(pipeline, browser))
            tasks = (from_browser, from_pipeline)
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
                if from_browser in done:
                    return
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    except WebSocketDisconnect:
        return
    except ConnectionClosedOK:
        pass
    except (ConnectionClosed, InvalidHandshake, OSError, TimeoutError):
        close_code = 1011

    try:
        await browser.close(code=close_code)
    except (WebSocketDisconnect, OSError):
        pass
