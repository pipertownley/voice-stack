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

thinking_enabled = os.environ.get("THINKING_ENABLED", "true").lower() == "true"
reasoning_effort = os.environ.get("REASONING_EFFORT", "high")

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


async def save_conversation_turns(turns: list[dict]):
    """Persist conversation history for each speaker that appeared."""
    if not turns:
        return

    speakers: dict[str, list[dict]] = defaultdict(list)
    for turn in turns:
        sid = turn.get("speaker_id") or "__agent__"
        speakers[sid].append(turn)

    for sid, speaker_turns in speakers.items():
        if sid == "__agent__":
            continue
        try:
            blob = json.dumps(speaker_turns)
            await remember_fact("_last_conversation", blob, sid)
            logger.info("saved conversation for speaker %s (%d turns)", sid, len(speaker_turns))
        except Exception as e:
            logger.warning("failed to save conversation for speaker %s: %s", sid, e)


async def load_conversation(speaker_id: str) -> str:
    """Load previous conversation for a speaker."""
    try:
        result = await recall_fact("_last_conversation", speaker_id)
        if result and result != "no fact found":
            return result
    except Exception:
        pass
    return ""


async def summarize_and_close(session_id: str):
    """Save conversation, extract facts per speaker, then free RAM."""
    turns = conversations.pop(session_id, [])
    if not turns or len(turns) < 2:
        return

    await save_conversation_turns(turns)

    speakers_in_session: dict[str, str] = {}
    for turn in turns:
        sid = turn.get("speaker_id")
        label = turn.get("speaker", "Unknown User")
        if sid and sid not in speakers_in_session:
            speakers_in_session[sid] = label

    for sid, label in speakers_in_session.items():
        speaker_turns = [t for t in turns if t.get("speaker_id") == sid]
        msgs: list[dict] = [
            {
                "role": "system",
                "content": (
                    f"Extract important facts about {label}. "
                    "Only call remember_fact for things you'd need in future conversations "
                    "(names, preferences, important context). Skip trivia."
                ),
            },
        ]
        for turn in speaker_turns:
            if turn.get("role") == "user":
                msgs.append({"role": "user", "content": turn["text"]})
            else:
                msgs.append({
                    "role": "assistant",
                    "content": turn["text"],
                })

        try:
            await run_llm(msgs, speaker_id=sid)
            logger.info("session %s summarized for speaker %s", session_id, label)
        except Exception as e:
            logger.error("session %s summarization failed for speaker %s: %s", session_id, label, e)


def schedule_idle_cleanup(session_id: str):
    """Reset idle timer. Fires after SESSION_TIMEOUT seconds of no activity."""
    existing = session_timers.pop(session_id, None)
    if existing:
        existing.cancel()

    async def delayed():
        await asyncio.sleep(SESSION_TIMEOUT)
        await summarize_and_close(session_id)
        session_timers.pop(session_id, None)

    session_timers[session_id] = asyncio.create_task(delayed())
    logger.debug("session %s idle timer reset: %ds", session_id, SESSION_TIMEOUT)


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
    transcript: dict
    speaker_id: str
    speaker_label: str | None = None


class AgentResponse(BaseModel):
    text: str
    thinking: str | None = None
    tool_calls: list[dict] | None = None


def today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def build_prompt(payload: SegmentPayload, facts: str, previous: str = "") -> list[dict]:
    history = conversations.get(payload.session_id, [])

    system_content = SYSTEM_PROMPT.format(
        context=facts,
        date=today_str(),
    )
    if previous:
        system_content += f"\n\n## Previous conversation\n{previous}"

    messages: list[dict] = [
        {"role": "system", "content": system_content},
    ]

    for turn in history:
        if turn.get("role") == "agent":
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn["text"]}
            if turn.get("reasoning"):
                assistant_msg["reasoning_content"] = turn["reasoning"]
            messages.append(assistant_msg)
        else:
            speaker = turn.get("speaker", "Unknown")
            messages.append({"role": "user", "content": f"[{speaker}]: {turn['text']}"})

    current_speaker = payload.speaker_label or "Unknown"
    messages.append({"role": "user", "content": f"[{current_speaker}]: {payload.transcript.get('text', '')}"})
    return messages


async def run_llm(messages: list[dict], speaker_id: str | None = None) -> tuple[str, str | None, list[dict] | None]:
    if not client:
        return ("no LLM configured", None, None)

    tool_map = make_tool_map(speaker_id)
    tool_calls_log: list[dict] = []

    kwargs: dict[str, Any] = dict(
        model=LLM_MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )
    if thinking_enabled:
        kwargs["reasoning_effort"] = reasoning_effort
        kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
    else:
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    try:
        resp = await client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message

        loop_count = 0
        while msg.tool_calls and loop_count < 5:
            loop_count += 1
            messages.append(msg)
            for tc in msg.tool_calls:
                fn = tc.function
                try:
                    args = json.loads(fn.arguments)
                except json.JSONDecodeError:
                    args = {}
                handler = tool_map.get(fn.name)
                result = await handler(args) if handler else "unknown tool"
                logger.info("tool call: %s(%s) -> %s", fn.name, fn.arguments, result)
                tool_calls_log.append({"name": fn.name, "arguments": fn.arguments, "result": result})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            resp = await client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message

        messages.append(msg)

        thinking = (getattr(msg, "reasoning_content", None) or None) if thinking_enabled else None
        text = msg.content or ""
        return (text.strip(), thinking, tool_calls_log if tool_calls_log else None)
    except Exception as e:
        logger.error("LLM failed: %s", e)
        return ("Sorry, trouble processing.", None, None)


class ConfigUpdate(BaseModel):
    thinking_enabled: bool | None = None
    reasoning_effort: str | None = None


@app.get("/config")
async def get_config():
    return {"thinking_enabled": thinking_enabled, "reasoning_effort": reasoning_effort}


@app.post("/config")
async def update_config(body: ConfigUpdate):
    global thinking_enabled, reasoning_effort
    if body.thinking_enabled is not None:
        thinking_enabled = body.thinking_enabled
    if body.reasoning_effort is not None:
        reasoning_effort = body.reasoning_effort
    logger.info("config updated: thinking=%s effort=%s", thinking_enabled, reasoning_effort)
    return {"thinking_enabled": thinking_enabled, "reasoning_effort": reasoning_effort}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(text="ok")


@app.post("/close")
async def close_session(payload: SegmentPayload):
    logger.info("closing session %s", payload.session_id)
    await summarize_and_close(payload.session_id)
    session_timers.pop(payload.session_id, None)
    return {"status": "ok"}


@app.post("/", response_model=AgentResponse)
async def receive_segment(payload: SegmentPayload):
    logger.info("segment from %s: %s",
                payload.speaker_label or payload.speaker_id,
                payload.transcript.get("text", ""))

    schedule_idle_cleanup(payload.session_id)

    is_first = len(conversations[payload.session_id]) == 0
    speaker_id = payload.speaker_id or None

    if is_first:
        previous = await load_conversation(payload.speaker_id)
        facts_context = ""
        facts = await recall_my_facts(payload.speaker_id)
        if facts:
            fact_lines = "\n".join(f"  {f['key']}: {f['value']}" for f in facts)
            facts_context = f"Known about speaker {payload.speaker_id}:\n{fact_lines}\n"
    else:
        previous = ""
        facts_context = ""

    if not client:
        response_text = payload.transcript.get("text", "")
        thinking = None
        tool_calls = None
    else:
        messages = build_prompt(payload, facts_context, previous)
        response_text, thinking, tool_calls = await run_llm(messages, speaker_id=speaker_id)

    conversations[payload.session_id].append({
        "role": "user",
        "text": payload.transcript.get("text", ""),
        "speaker": payload.speaker_label or "Unknown User",
        "speaker_id": payload.speaker_id,
    })
    conversations[payload.session_id].append({
        "role": "agent",
        "text": response_text,
        "reasoning": thinking,
    })

    schedule_idle_cleanup(payload.session_id)

    return AgentResponse(text=response_text, thinking=thinking, tool_calls=tool_calls)
