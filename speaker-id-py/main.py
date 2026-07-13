import os
import tempfile
import time
from contextlib import asynccontextmanager

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from log_config import configure_logging, get_logger, reset_trace_ids, set_trace_ids
from model import TitaNetEmbedder

configure_logging("speaker-id")
logger = get_logger(__name__)

EXPECTED_CONTENT_TYPE = "audio/L16;rate=16000"
MODEL_NAME = os.environ.get("MODEL_NAME", "titanet_large")

model: TitaNetEmbedder | None = None
model_device: torch.device = torch.device("cpu")


def load_model(model_name: str) -> TitaNetEmbedder:
    return TitaNetEmbedder.from_pretrained(model_name)


def infer_device() -> torch.device:
    if os.environ.get("DEVICE") == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("DEVICE") == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if os.environ.get("DEVICE") == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_device
    logger.info("loading model", model_name=MODEL_NAME)
    model = load_model(MODEL_NAME)
    model_device = infer_device()
    model = model.to(model_device)
    logger.info("model loaded", device=str(model_device))
    yield


app = FastAPI(title="speaker-id", lifespan=lifespan)


@app.middleware("http")
async def trace_middleware(request: Request, call_next):
    sid = request.headers.get("X-Session-ID", "")
    tid = request.headers.get("X-Turn-ID", "")
    tokens = set_trace_ids(sid, tid)

    body_size = request.headers.get("content-length", "0")
    logger.info(
        "incoming request",
        method=request.method,
        path=request.url.path,
        body_size=int(body_size) if body_size.isdigit() else 0,
    )
    start = time.monotonic()

    try:
        response = await call_next(request)
    except Exception:
        duration_ms = int((time.monotonic() - start) * 1000)
        logger.exception("request failed", method=request.method, path=request.url.path, duration_ms=duration_ms)
        reset_trace_ids(tokens)
        raise

    duration_ms = int((time.monotonic() - start) * 1000)
    logger.info(
        "incoming response",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        duration_ms=duration_ms,
    )
    reset_trace_ids(tokens)
    return response


class EmbedResponse(BaseModel):
    embedding: list[float]


class HealthResponse(BaseModel):
    status: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok")


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: Request):
    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("audio/L16"):
        return JSONResponse(
            status_code=400,
            content={"error": f"expected Content-Type: {EXPECTED_CONTENT_TYPE}"},
        )
    if "rate=16000" not in content_type.replace(" ", ""):
        return JSONResponse(
            status_code=400,
            content={"error": "sample rate must be 16000 Hz"},
        )

    body = await request.body()
    if len(body) % 2 != 0:
        return JSONResponse(
            status_code=400,
            content={"error": "PCM data length must be even"},
        )

    try:
        samples = np.frombuffer(body, dtype=np.int16).astype(np.float32) / 32768.0
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, samples, samplerate=16000, subtype="PCM_16")
            embedding = await run_in_threadpool(model.embed, tmp.name)
        logger.info("embed completed", sample_count=len(samples), embedding_dim=len(embedding))
        return EmbedResponse(embedding=embedding)
    except Exception as e:
        logger.exception("embed failed")
        return JSONResponse(
            status_code=500,
            content={"error": f"embedding failed: {e}"},
        )
