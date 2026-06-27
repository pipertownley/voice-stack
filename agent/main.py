import logging

from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="agent")


class HealthResponse(BaseModel):
    status: str


class AgentResponse(BaseModel):
    text: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="ok")


@app.post("/", response_model=AgentResponse)
async def receive_segment(request: Request):
    payload: Any = await request.json()
    logger.info("received segment: %s", payload)
    return AgentResponse(text="Hello, I received your message.")
