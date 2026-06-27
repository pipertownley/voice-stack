import asyncio
import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from typing import Any

import httpx
from fastapi import FastAPI
from openai import AsyncOpenAI
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LLM_URL = os.environ.get("LLM_URL", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "none")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2")
AI_MEMORY_URL = os.environ.get("AI_MEMORY_URL", "http://ai-memory:3000")
SESSION_TIMEOUT = int(os.environ.get("AGENT_SESSION_TIMEOUT_SECS", "60"))

client = AsyncOpenAI(base_url=LLM_URL, api_key=LLM_API_KEY) if LLM_URL and LLM_API_KEY != "none" else None

app = FastAPI(title="agent")

conversations: dict[str, list[dict]] = defaultdict(list)
session_timers: dict[str, asyncio.Task] = {}
store_ensured = False

_http: httpx.AsyncClient | None = None


def get_http() -> httpx.AsyncClient:
    global _http
    if _http is None:
        _http = httpx.AsyncClient(timeout=httpx.Timeout(10.0))
    return _http


async def ensure_store():
    global store_ensured
    if store_ensured:
        return
    http = get_http()
    try:
        r = await http.post(
            f"{AI_MEMORY_URL}/stores",
            json={"name": "agent_facts", "indexed_fields": ["key"]},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        store_ensured = True
        logger.info("agent_facts store ensured")
    except Exception:
        store_ensured = True


async def remember_fact(key: str, value: str) -> str:
    await ensure_store()
    http = get_http()
    try:
        r = await http.post(
            f"{AI_MEMORY_URL}/stores/agent_facts/items",
            json={"data": {"key": key, "value": value}},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        return f"remembered: {key}"
    except Exception as e:
        logger.warning("remember_fact failed: %s", e)
        return f"failed to remember: {e}"


async def recall_fact(key: str) -> str:
    await ensure_store()
    http = get_http()
    try:
        r = await http.get(
            f"{AI_MEMORY_URL}/stores/agent_facts/items",
            params={"field": "key", "value": key},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        items = r.json()
        if items:
            values = [i["data"].get("value", "") for i in items]
            return ", ".join(values)
        return "no fact found"
    except Exception as e:
        logger.warning("recall_fact failed: %s", e)
        return f"failed to recall: {e}"


FACT_TOOL = {
    "type": "function",
    "function": {
        "name": "remember_fact",
        "description": "Remember a fact about the user for future conversations. Call when user shares something you should retain (name, preference, context).",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "fact key, e.g. user_name"},
                "value": {"type": "string", "description": "fact value, e.g. Alice"},
            },
            "required": ["key", "value"],
        },
    },
}

RECALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_fact",
        "description": "Recall a previously stored fact about the user. Call when you need context from past conversations.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "fact key to recall"},
            },
            "required": ["key"],
        },
    },
}

TOOLS = [FACT_TOOL, RECALL_TOOL]
TOOL_MAP = {
    "remember_fact": lambda args: remember_fact(args["key"], args["value"]),
    "recall_fact": lambda args: recall_fact(args["key"]),
}


class HealthResponse(BaseModel):
    text: str


class SegmentPayload(BaseModel):
    session_id: str
    segment: dict
    transcript: dict
    speaker_id: str
    speaker_label: str | None = None


class AgentResponse(BaseModel):
    text: str
    thinking: str | None = None


SYSTEM_PROMPT = """You are a conversational voice agent. Keep responses concise — this is spoken conversation, not text chat.
Use natural language, short sentences, and occasional pauses.
If you don't know something, say so briefly.
Don't over-explain. Be friendly and helpful.
Use recall_fact to pull context from past conversations.
Use remember_fact when the user shares something worth retaining.

Current date: {date}"""


def today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def build_prompt(session_id: str, payload: SegmentPayload) -> list[dict]:
    speaker_name = payload.speaker_label or "User"
    history = conversations.get(session_id, [])

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(date=today_str())},
    ]

    for turn in history:
        role = "assistant" if turn.get("role") == "agent" else "user"
        content = turn["text"]
        if turn.get("role") == "user" and turn.get("speaker"):
            content = f"[{turn['speaker']}]: {content}"
        messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": f"[{speaker_name}]: {payload.transcript.get('text', '')}"})
    return messages


async def run_llm(messages: list[dict]) -> tuple[str, str | None]:
    if not client:
        return ("Echo: no LLM configured", None)

    try:
        resp = await client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        loop_count = 0
        while msg.tool_calls and loop_count < 5:
            loop_count += 1
            messages.append({
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            })
            for tc in msg.tool_calls:
                fn = tc.function
                args = json.loads(fn.arguments)
                handler = TOOL_MAP.get(fn.name)
                result = await handler(args) if handler else "unknown tool"
                logger.info("tool call: %s(%s) → %s", fn.name, fn.arguments, result)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

            resp = await client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
            msg = resp.choices[0].message

        full = msg.content or ""
        if "THINKING:" in full:
            parts = full.split("THINKING:", 1)
            thinking = parts[0].strip()
            text = parts[1].strip()
        else:
            text = full.strip()
            thinking = None
        return (text, thinking)
    except Exception as e:
        logger.error("LLM failed: %s", e)
        return ("Sorry, trouble processing.", None)


async def summarize_session(session_id: str):
    turns = conversations.pop(session_id, [])
    if not turns or len(turns) < 2:
        return

    msgs: list[dict] = [
        {"role": "system", "content": "Extract important facts from this conversation. Only call remember_fact for things you'd need in future conversations (names, preferences, important context). Skip trivia."},
    ]
    for turn in turns:
        role = "assistant" if turn.get("role") == "agent" else "user"
        content = turn["text"]
        if turn.get("role") == "user" and turn.get("speaker"):
            content = f"[{turn['speaker']}]: {content}"
        msgs.append({"role": role, "content": content})

    try:
        await run_llm(msgs)
        logger.info("session %s summarized", session_id)
    except Exception as e:
        logger.error("session %s summarization failed: %s", session_id, e)


def schedule_summarization(session_id: str):
    existing = session_timers.pop(session_id, None)
    if existing:
        existing.cancel()

    async def delayed():
        await asyncio.sleep(SESSION_TIMEOUT)
        await summarize_session(session_id)
        session_timers.pop(session_id, None)

    session_timers[session_id] = asyncio.create_task(delayed())
    logger.debug("session %s timer reset: %ds", session_id, SESSION_TIMEOUT)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(text="ok")


@app.post("/close")
async def close_session(payload: SegmentPayload):
    logger.info("closing session %s", payload.session_id)
    await summarize_session(payload.session_id)
    session_timers.pop(payload.session_id, None)
    return {"status": "ok"}


@app.post("/", response_model=AgentResponse)
async def receive_segment(payload: SegmentPayload):
    logger.info("segment from %s: %s",
                payload.speaker_label or payload.speaker_id,
                payload.transcript.get("text", ""))

    schedule_summarization(payload.session_id)

    conversations[payload.session_id].append({
        "role": "user",
        "text": payload.transcript.get("text", ""),
        "speaker": payload.speaker_label or "User",
    })

    if not client:
        response_text = "Echo: " + payload.transcript.get("text", "")
        thinking = None
    else:
        messages = build_prompt(payload.session_id, payload)
        response_text, thinking = await run_llm(messages)

    conversations[payload.session_id].append({
        "role": "agent",
        "text": response_text,
    })

    return AgentResponse(text=response_text, thinking=thinking)
