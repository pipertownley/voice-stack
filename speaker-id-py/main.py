import asyncio
import os
import tempfile
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from identity import EMBEDDING_DIM, IdentityService, NamedSourceMergeError, UnknownSpeakerError
from log_config import configure_logging, get_logger, reset_trace_ids, set_trace_ids
from settings import Settings
from store import VALID_ROLES, Store

configure_logging("speaker-id")
logger = get_logger(__name__)

EXPECTED_CONTENT_TYPE = "audio/L16;rate=16000"

settings = Settings()
identity: IdentityService | None = None


def infer_device():
    # torch is imported lazily so the test suite can import this module
    # without the NeMo/torch stack installed.
    import torch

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


def make_embedder(model):
    import soundfile as sf

    async def embed_pcm(pcm: bytes) -> np.ndarray:
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

        def _run() -> list[float]:
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                sf.write(tmp.name, samples, samplerate=16000, subtype="PCM_16")
                return model.embed(tmp.name)

        return np.asarray(await run_in_threadpool(_run), dtype=np.float32)

    return embed_pcm


@asynccontextmanager
async def lifespan(app: FastAPI):
    global identity
    from model import TitaNetEmbedder

    logger.info("loading model", model_name=settings.model_name)
    model = TitaNetEmbedder.from_pretrained(settings.model_name)
    device = infer_device()
    model = model.to(device)
    logger.info("model loaded", device=str(device))

    store = Store(settings.db_path)
    if store.ensure_model(settings.model_name, EMBEDDING_DIM):
        logger.warning("model or dimension changed; wiped stored embeddings")
    identity = IdentityService(store, settings, make_embedder(model))
    speakers, embeddings = identity.counts()
    logger.info("identity store ready", db_path=settings.db_path, speakers=speakers, embeddings=embeddings)

    purge_task = asyncio.create_task(identity.purge_loop())
    yield
    purge_task.cancel()
    store.close()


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


async def read_pcm(request: Request) -> bytes:
    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("audio/L16"):
        raise HTTPException(status_code=400, detail=f"expected Content-Type: {EXPECTED_CONTENT_TYPE}")
    if "rate=16000" not in content_type.replace(" ", ""):
        raise HTTPException(status_code=400, detail="sample rate must be 16000 Hz")

    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="empty PCM body")
    if len(body) % 2 != 0:
        raise HTTPException(status_code=400, detail="PCM data length must be even")
    return body


class CandidateInfo(BaseModel):
    speaker_id: str
    label: str | None
    distance: float


class IdentifyResponse(BaseModel):
    speaker_id: str
    role: str
    label: str | None
    verdict: str  # "matched" | "folded" | "ambiguous" | "new"
    provisional: bool
    distance: float | None
    accumulated: bool
    duration_ms: int
    resolved_from: str | None = None
    candidates: list[CandidateInfo] = []


class EnrollResponse(BaseModel):
    speaker_id: str
    merged: bool


class LabelRequest(BaseModel):
    label: str


class LabelResponse(BaseModel):
    speaker_id: str
    merged: bool
    merged_from: str | None


class SpeakerInfo(BaseModel):
    id: str
    name: str | None
    role: str
    provisional: bool
    created_at: str
    pool_size: int


class ImportRequest(BaseModel):
    speakers: list[dict]


class HealthResponse(BaseModel):
    status: str
    model: str
    speakers: int
    embeddings: int


@app.get("/health", response_model=HealthResponse)
async def health_check():
    speakers, embeddings = identity.counts() if identity else (0, 0)
    return HealthResponse(
        status="ok" if identity else "loading",
        model=settings.model_name,
        speakers=speakers,
        embeddings=embeddings,
    )


@app.post("/identify", response_model=IdentifyResponse)
async def identify(request: Request):
    pcm = await read_pcm(request)
    session_id = request.headers.get("X-Session-ID") or None
    hint_id = request.headers.get("X-Current-Speaker") or None
    try:
        result = await identity.identify(pcm, session_id=session_id, hint_id=hint_id)
    except Exception as e:
        logger.exception("identify failed")
        return JSONResponse(status_code=500, content={"error": f"identify failed: {e}"})
    return IdentifyResponse(
        **{**result.__dict__, "candidates": [c.__dict__ for c in result.candidates]}
    )


@app.post("/enroll", response_model=EnrollResponse)
async def enroll(request: Request, role: str, name: str):
    if role not in VALID_ROLES:
        raise HTTPException(status_code=400, detail=f"role must be one of {VALID_ROLES}")
    if not name.strip():
        raise HTTPException(status_code=400, detail="name must not be empty")
    pcm = await read_pcm(request)
    try:
        result = await identity.enroll(role, name.strip(), pcm)
    except Exception as e:
        logger.exception("enroll failed")
        return JSONResponse(status_code=500, content={"error": f"enroll failed: {e}"})
    return EnrollResponse(**result.__dict__)


@app.put("/speakers/{speaker_id}/label", response_model=LabelResponse)
async def set_label(speaker_id: str, body: LabelRequest):
    if not body.label.strip():
        raise HTTPException(status_code=400, detail="label must not be empty")
    try:
        result = await identity.set_label(speaker_id, body.label.strip())
    except UnknownSpeakerError:
        raise HTTPException(status_code=404, detail=f"unknown speaker: {speaker_id}")
    return LabelResponse(**result.__dict__)


@app.get("/speakers/{a_id}/compare/{b_id}")
async def compare_speakers(a_id: str, b_id: str):
    try:
        return identity.compare(a_id, b_id)
    except UnknownSpeakerError as e:
        raise HTTPException(status_code=404, detail=f"no embeddings for speaker: {e}")


@app.post("/speakers/{source_id}/merge-into/{target_id}")
async def merge_speakers(source_id: str, target_id: str):
    try:
        merged = await identity.merge(source_id, target_id)
    except UnknownSpeakerError:
        raise HTTPException(status_code=404, detail=f"unknown speaker: {target_id}")
    except NamedSourceMergeError:
        raise HTTPException(
            status_code=409,
            detail=f"speaker {source_id} is named; merge it by labeling instead",
        )
    return {"speaker_id": target_id, "merged": merged}


@app.get("/speakers", response_model=list[SpeakerInfo])
async def list_speakers():
    return [SpeakerInfo(**s) for s in identity.store.list_speakers()]


@app.get("/speakers/{speaker_id}", response_model=SpeakerInfo)
async def get_speaker(speaker_id: str):
    for s in identity.store.list_speakers():
        if s["id"] == speaker_id:
            return SpeakerInfo(**s)
    raise HTTPException(status_code=404, detail=f"unknown speaker: {speaker_id}")


@app.post("/admin/import")
async def admin_import(body: ImportRequest):
    for spec in body.speakers:
        if "id" not in spec or spec.get("role") not in VALID_ROLES:
            raise HTTPException(status_code=400, detail="each speaker needs an id and a valid role")
    imported = await identity.import_speakers(body.speakers)
    logger.info("imported speakers", count=imported)
    return {"imported": imported}
