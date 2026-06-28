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
PIPELINE_URL = os.environ.get("PIPELINE_URL", "http://audio-pipeline:3002")
PROMPT_FILE = os.environ.get("AGENT_PROMPT_FILE", "")

SYSTEM_PROMPT = ""
if PROMPT_FILE:
    with open(PROMPT_FILE) as f:
        SYSTEM_PROMPT = f.read()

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
            json={"name": "agent_facts", "indexed_fields": ["speaker_id", "key"]},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        store_ensured = True
        logger.info("agent_facts store ensured")
    except Exception as e:
        logger.error("ensure_store failed: %s", e)


async def remember_fact(key: str, value: str, speaker_id: str | None = None) -> str:
    await ensure_store()
    if not speaker_id:
        return "no speaker to associate fact with"
    http = get_http()
    try:
        r = await http.post(
            f"{AI_MEMORY_URL}/stores/agent_facts/items",
            json={"data": {"speaker_id": speaker_id, "key": key, "value": value}},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        return f"remembered: {key}"
    except Exception as e:
        logger.warning("remember_fact failed: %s", e)
        return f"failed to remember: {e}"


async def recall_fact(key: str, speaker_id: str | None = None) -> str:
    await ensure_store()
    if not speaker_id:
        return "no speaker to recall facts for"
    http = get_http()
    try:
        r = await http.get(
            f"{AI_MEMORY_URL}/stores/agent_facts/items",
            params={"speaker_id": speaker_id, "key": key},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        items = r.json()
        if items:
            values = list(dict.fromkeys(i["data"].get("value", "") for i in items))
            return ", ".join(values)
        return "no fact found"
    except Exception as e:
        logger.warning("recall_fact failed: %s", e)
        return f"failed to recall: {e}"


async def recall_my_facts(speaker_id: str) -> list[dict]:
    await ensure_store()
    http = get_http()
    try:
        r = await http.get(
            f"{AI_MEMORY_URL}/stores/agent_facts/items",
            params={"speaker_id": speaker_id},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        items = r.json()
        return [
            {"key": item["data"].get("key", ""), "value": item["data"].get("value", "")}
            for item in items
        ]
    except Exception as e:
        logger.warning("recall_my_facts failed: %s", e)
        return []


async def set_speaker_name(name: str, speaker_id: str | None = None) -> str:
    if not speaker_id:
        return "no speaker to name"
    http = get_http()
    try:
        r = await http.post(
            f"{PIPELINE_URL}/speakers/set-label",
            json={"speaker_id": speaker_id, "label": name},
        )
        r.raise_for_status()
        return f"speaker named: {name}"
    except Exception as e:
        logger.warning("set_speaker_name failed: %s", e)
        return f"failed to set name: {e}"


FACT_TOOL = {
    "type": "function",
    "function": {
        "name": "remember_fact",
        "description": "Remember a fact about the current speaker for future conversations. Call when the user shares something you should retain (name, preference, context).",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "fact key in lowercase_snake_case, e.g. user_name"},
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
        "description": "Recall a previously stored fact about the current speaker. Use when you need context from past conversations.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "fact key to recall"},
            },
            "required": ["key"],
        },
    },
}

SET_NAME_TOOL = {
    "type": "function",
    "function": {
        "name": "set_speaker_name",
        "description": "Save the current speaker's name so future sessions greet them by name.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "the speaker's name"},
            },
            "required": ["name"],
        },
    },
}

TOOLS = [FACT_TOOL, RECALL_TOOL, SET_NAME_TOOL]


def make_tool_map(speaker_id: str | None) -> dict:
    return {
        "remember_fact": lambda args: remember_fact(args["key"], args["value"], speaker_id),
        "recall_fact": lambda args: recall_fact(args["key"], speaker_id),
        "set_speaker_name": lambda args: set_speaker_name(args["name"], speaker_id),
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


def today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def build_prompt(payload: SegmentPayload, speaker_context: str) -> list[dict]:
    speaker_name = payload.speaker_label or "unknown"
    history = conversations.get(payload.session_id, [])

    system_content = SYSTEM_PROMPT.format(
        context=speaker_context,
        date=today_str(),
    )

    messages: list[dict] = [
        {"role": "system", "content": system_content},
    ]

    for turn in history:
        role = "assistant" if turn.get("role") == "agent" else "user"
        content = turn["text"]
        if turn.get("role") == "user" and turn.get("speaker"):
            content = f"[{turn['speaker']}]: {content}"
        messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": f"[{speaker_name}]: {payload.transcript.get('text', '')}"})
    return messages


async def run_llm(messages: list[dict], speaker_id: str | None = None) -> tuple[str, str | None]:
    if not client:
        return ("no LLM configured", None)

    tool_map = make_tool_map(speaker_id)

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
                handler = tool_map.get(fn.name)
                result = await handler(args) if handler else "unknown tool"
                logger.info("tool call: %s(%s) -> %s", fn.name, fn.arguments, result)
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
        await run_llm(msgs, speaker_id=None)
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

    is_first = len(conversations[payload.session_id]) == 0

    conversations[payload.session_id].append({
        "role": "user",
        "text": payload.transcript.get("text", ""),
        "speaker": payload.speaker_label or "User",
    })

    speaker_id = payload.speaker_id or None
    is_first = not conversations.get(payload.session_id, [])[:-1]

    if is_first:
        label = payload.speaker_label or "unknown"
        context = f"Current speaker: {label}\n"
        facts = await recall_my_facts(payload.speaker_id)
        if facts:
            fact_lines = "\n".join(f"  {f['key']}: {f['value']}" for f in facts)
            context += f"Known about this speaker:\n{fact_lines}\n"
        context += f"Speaker ID: {payload.speaker_id}"
    else:
        context = f"Current speaker: {payload.speaker_label or payload.speaker_id}"

    if not client:
        response_text = payload.transcript.get("text", "")
        thinking = None
    else:
        messages = build_prompt(payload, context)
        response_text, thinking = await run_llm(messages, speaker_id=speaker_id)

    conversations[payload.session_id].append({
        "role": "agent",
        "text": response_text,
    })

    return AgentResponse(text=response_text, thinking=thinking)
