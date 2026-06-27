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


def load_model(path: str) -> SpeakerEmbeddingCNN:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "model" in state:
        state = state["model"]

    embed_dim = list(state.values())[0].shape[0] if list(state.values())[0].dim() > 1 else 128
    for k, v in state.items():
        if "embedding_layer.weight" in k:
            embed_dim = v.shape[0]
            break

    m = SpeakerEmbeddingCNN(embedding_dim=embed_dim).eval()
    m.load_state_dict(state, strict=False)
    return m


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    print(f"loading model from {MODEL_PATH}")
    model = load_model(MODEL_PATH)
    if os.environ.get("DEVICE") == "cuda" and torch.cuda.is_available():
        model = model.cuda()
        print("moved to cuda")
    elif torch.backends.mps.is_available():
        model = model.to("mps")
        print("moved to mps")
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
    if "rate=16000" not in content_type:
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

    samples = np.frombuffer(body, dtype=np.int16).astype(np.float32) / 32768.0
    waveform = torch.from_numpy(samples).unsqueeze(0)

    embedding = await run_in_threadpool(model.embed, waveform)
    return EmbedResponse(embedding=embedding)
