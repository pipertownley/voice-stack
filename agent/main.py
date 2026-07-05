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

_http: httpx.AsyncClient | None = None


def get_http() -> httpx.AsyncClient:
    global _http
    if _http is None:
        _http = httpx.AsyncClient(timeout=httpx.Timeout(10.0))
    return _http


async def remember_fact(key: str, content: Any, category: str = "general", speaker_id: str | None = None) -> str:
    if not speaker_id:
        return "no speaker to associate fact with"
    http = get_http()
    try:
        r = await http.post(
            f"{AI_MEMORY_URL}/speakers/{speaker_id}/memories",
            json={"key": key, "content": content, "category": category},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        return f"remembered: {key}"
    except Exception as e:
        logger.warning("remember_fact failed: %s", e)
        return f"failed to remember: {e}"


async def recall_fact(key: str, speaker_id: str | None = None) -> str:
    if not speaker_id:
        return "no speaker to recall facts for"
    http = get_http()
    try:
        r = await http.get(
            f"{AI_MEMORY_URL}/speakers/{speaker_id}/memories/{key}",
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        data = r.json()
        content = data.get("content")
        if content is None:
            return "no memory found"
        return content if isinstance(content, str) else json.dumps(content)
    except Exception as e:
        logger.warning("recall_fact failed: %s", e)
        return f"failed to recall: {e}"


async def recall_all_facts(speaker_id: str | None = None) -> str:
    if not speaker_id:
        return "no speaker"
    http = get_http()
    try:
        r = await http.get(
            f"{AI_MEMORY_URL}/speakers/{speaker_id}/memories",
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        items = r.json()
        if not items:
            return "no memories stored"
        lines = [f"{m['key']}: {json.dumps(m['content']) if not isinstance(m['content'], str) else m['content']} [{m.get('category','general')}]" for m in items]
        return "\n".join(lines)
    except Exception as e:
        logger.warning("recall_all_facts failed: %s", e)
        return f"failed: {e}"


async def recall_category(category: str, speaker_id: str | None = None) -> str:
    if not speaker_id:
        return "no speaker"
    http = get_http()
    try:
        r = await http.get(
            f"{AI_MEMORY_URL}/speakers/{speaker_id}/memories",
            params={"category": category},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        items = r.json()
        if not items:
            return f"no memories in category '{category}'"
        lines = [f"{m['key']}: {json.dumps(m['content']) if not isinstance(m['content'], str) else m['content']}" for m in items]
        return "\n".join(lines)
    except Exception as e:
        logger.warning("recall_category failed: %s", e)
        return f"failed: {e}"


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

    http = get_http()
    for sid, speaker_turns in speakers.items():
        if sid == "__agent__":
            continue
        try:
            payload = {
                "session_id": "_last_",
                "turns": [
                    {
                        "speaker_id": sid,
                        "session_id": "_last_",
                        "role": "agent" if t.get("role") == "agent" else "user",
                        "speaker_label": t.get("speaker"),
                        "text": t.get("text", ""),
                        "reasoning": t.get("reasoning"),
                    }
                    for t in speaker_turns
                ],
            }
            r = await http.post(
                f"{AI_MEMORY_URL}/speakers/{sid}/turns",
                json=payload,
                headers={"X-Agent-Id": "agent"},
            )
            r.raise_for_status()
            logger.info("saved conversation for speaker %s (%d turns)", sid, len(speaker_turns))
        except Exception as e:
            logger.warning("failed to save conversation for speaker %s: %s", sid, e)


async def load_conversation(speaker_id: str) -> str:
    """Load previous conversation for a speaker."""
    http = get_http()
    try:
        r = await http.get(
            f"{AI_MEMORY_URL}/speakers/{speaker_id}/turns",
            params={"limit": 50},
            headers={"X-Agent-Id": "agent"},
        )
        r.raise_for_status()
        turns = r.json()
        if not turns:
            return ""
        lines = []
        for t in turns:
            who = t.get("speaker_label") or "Unknown"
            role = "Agent" if t.get("role") == "agent" else who
            lines.append(f"[{role}]: {t['text']}")
        return "\n".join(lines)
    except Exception:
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
        "description": "Store a memory about the current speaker. Content can be a string or a JSON object. Use categories: identity (name, traits), preference (likes, dislikes), context (projects, status), general.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "memory key in lowercase_snake_case, e.g. user_name, favorite_color"},
                "content": {"description": "memory content — string like 'Piper' or object like {'tone':'casual','verbosity':'short'}"},
                "category": {"type": "string", "description": "category: identity, preference, context, general"},
            },
            "required": ["key", "content"],
        },
    },
}

RECALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_fact",
        "description": "Recall a specific memory about the current speaker by key.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "memory key to recall"},
            },
            "required": ["key"],
        },
    },
}

RECALL_ALL_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_all_facts",
        "description": "Recall ALL stored memories about the current speaker. Use when you need a full view of what you know about them.",
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
}

RECALL_CATEGORY_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_category",
        "description": "Recall all memories in a specific category about the current speaker. Categories: identity, preference, context, general.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "category: identity, preference, context, general"},
            },
            "required": ["category"],
        },
    },
}

SET_NAME_TOOL = {
    "type": "function",
    "function": {
        "name": "set_speaker_name",
        "description": "Label the current speaker. This permanently stores their name and creates a user_name memory automatically.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "the speaker's name"},
            },
            "required": ["name"],
        },
    },
}

TOOLS = [FACT_TOOL, RECALL_TOOL, RECALL_ALL_TOOL, RECALL_CATEGORY_TOOL, SET_NAME_TOOL]


def make_tool_map(speaker_id: str | None) -> dict:
    return {
        "remember_fact": lambda args: remember_fact(args.get("key",""), args.get("content",""), args.get("category","general"), speaker_id),
        "recall_fact": lambda args: recall_fact(args["key"], speaker_id),
        "recall_all_facts": lambda args: recall_all_facts(speaker_id),
        "recall_category": lambda args: recall_category(args["category"], speaker_id),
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




def build_prompt(payload: SegmentPayload, previous: str = "") -> list[dict]:
    history = conversations.get(payload.session_id, [])

    system_content = SYSTEM_PROMPT
    if previous:
        system_content += f"\n\n## Previous conversation\n{previous}"

    messages: list[dict] = [
        {"role": "system", "content": system_content},
    ]

    current_speaker = payload.speaker_label or "Unknown"
    for turn in history:
        if turn.get("role") == "agent":
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn["text"]}
            if turn.get("reasoning"):
                assistant_msg["reasoning_content"] = turn["reasoning"]
            messages.append(assistant_msg)
        else:
            speaker = turn.get("speaker", "Unknown")
            messages.append({"role": "user", "content": f"[{speaker}]: {turn['text']}"})

    date_line = f"{datetime.now().strftime('%Y-%m-%d %H:%M')}. "
    messages.append({"role": "user", "content": f"{date_line}[{current_speaker}]: {payload.transcript.get('text', '')}"})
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
    else:
        previous = ""

    if not client:
        response_text = payload.transcript.get("text", "")
        thinking = None
        tool_calls = None
    else:
        messages = build_prompt(payload, previous)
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
