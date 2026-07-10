import os
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from model import SpeakerEmbeddingCNN

EXPECTED_CONTENT_TYPE = "audio/L16;rate=16000"
MODEL_PATH = os.environ.get("MODEL_PATH", "model/speakerCNN.plt")

model: SpeakerEmbeddingCNN | None = None
model_device: torch.device = torch.device("cpu")


def load_model(path: str) -> SpeakerEmbeddingCNN:
    return SpeakerEmbeddingCNN.from_pretrained(path)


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
    print(f"loading model from {MODEL_PATH}")
    model = load_model(MODEL_PATH)
    model_device = infer_device()
    model = model.to(model_device)
    print(f"moved model to {model_device}")
    yield


app = FastAPI(title="speaker-id", lifespan=lifespan)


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
        waveform = torch.from_numpy(samples).unsqueeze(0).to(model_device)
        embedding = await run_in_threadpool(model.embed, waveform)
        return EmbedResponse(embedding=embedding)
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"embedding failed: {e}"},
        )
