"""Tests for the MemoryService client."""

from unittest.mock import MagicMock

import pytest

from memory import MemoryService, attribute_turns


@pytest.fixture
def memory_service(mock_http_client) -> MemoryService:
    return MemoryService(
        http_client=mock_http_client,
        memory_url="http://memory",
    )


def _response(json_data, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_data
    resp.raise_for_status.return_value = None
    return resp


# --- attribution: the rule, tested directly, no HTTP -------------------

def test_attribute_turns_agent_reply_follows_last_user() -> None:
    # I1: the agent's reply is attributed to the user it answered.
    turns = [
        {"role": "user", "text": "hi", "speaker_id": "spk-1"},
        {"role": "agent", "text": "hello"},
    ]
    assert attribute_turns(turns) == {"spk-1": turns}


def test_attribute_turns_splits_between_speakers() -> None:
    # I1 + I3: each user owns their own turn; the agent reply follows the
    # most recent user, not the first.
    grouped = attribute_turns(
        [
            {"role": "user", "text": "a", "speaker_id": "spk-1"},
            {"role": "user", "text": "b", "speaker_id": "spk-2"},
            {"role": "agent", "text": "reply"},
        ]
    )
    assert list(grouped) == ["spk-1", "spk-2"]
    assert [t["text"] for t in grouped["spk-1"]] == ["a"]
    assert [t["text"] for t in grouped["spk-2"]] == ["b", "reply"]


def test_attribute_turns_orphan_before_user_dropped() -> None:
    # An agent turn with no preceding identified user has no owner.
    assert attribute_turns([{"role": "agent", "text": "orphan reply"}]) == {}


def test_attribute_turns_idless_user_does_not_blackhole_following_turns() -> None:
    # An id-less user turn is dropped (no owner) but must not swallow the
    # identified speaker's turns that follow it.
    grouped = attribute_turns(
        [
            {"role": "user", "text": "a1", "speaker_id": "spk-1"},
            {"role": "user", "text": "who am i", "speaker_id": None},
            {"role": "agent", "text": "reply"},
            {"role": "user", "text": "a2", "speaker_id": "spk-1"},
        ]
    )
    assert set(grouped) == {"spk-1"}
    assert [t["text"] for t in grouped["spk-1"]] == ["a1", "reply", "a2"]


def test_attribute_turns_idless_first_user_drops_only_its_own_exchange() -> None:
    # No identified speaker yet: the id-less user and its reply have nowhere to
    # go, but a later identified speaker is unaffected.
    grouped = attribute_turns(
        [
            {"role": "user", "text": "anon", "speaker_id": None},
            {"role": "agent", "text": "reply to anon"},
            {"role": "user", "text": "hi", "speaker_id": "spk-2"},
        ]
    )
    assert grouped == {"spk-2": [{"role": "user", "text": "hi", "speaker_id": "spk-2"}]}


# --- dispatch smoke: fan-out, routing, header. Payload *content* against
# the memory service is not a mock's job — see .scratch/attribution/. -----

async def test_save_conversation_turns_posts_once_per_group(
    memory_service, mock_http_client
) -> None:
    mock_http_client.post.return_value = _response({"saved": 1})

    await memory_service.save_conversation_turns(
        [
            {"role": "user", "text": "hi", "speaker": "Alice", "speaker_id": "spk-1"},
            {"role": "user", "text": "hey", "speaker": "Bob", "speaker_id": "spk-2"},
            {"role": "agent", "text": "hello"},
        ],
        agent_id="general",
        session_id="sess-1",
    )

    urls = [c.args[0] for c in mock_http_client.post.await_args_list]
    assert urls == [
        "http://memory/speakers/spk-1/turns",
        "http://memory/speakers/spk-2/turns",
    ]
    for c in mock_http_client.post.await_args_list:
        assert c.kwargs["headers"] == {"X-Agent-Id": "general"}


async def test_save_conversation_turns_no_group_no_post(
    memory_service, mock_http_client
) -> None:
    await memory_service.save_conversation_turns(
        [{"role": "agent", "text": "orphan reply"}],
        session_id="sess-1",
    )
    mock_http_client.post.assert_not_awaited()


async def test_recall_topic_sends_text_query(memory_service, mock_http_client) -> None:
    mock_http_client.post.return_value = _response(
        [
            {"role": "user", "speaker_label": "Alice", "text": "I love pizza"},
            {"role": "agent", "speaker_label": None, "text": "noted!"},
        ]
    )

    result = await memory_service.recall_topic("pizza", "spk-1")

    call = mock_http_client.post.await_args
    assert call.args[0] == "http://memory/speakers/spk-1/turns/search"
    assert call.kwargs["json"] == {"query": "pizza", "limit": 10}
    assert "[Alice]: I love pizza" in result
    assert "[Agent]: noted!" in result


async def test_recall_topic_no_speaker(memory_service, mock_http_client) -> None:
    result = await memory_service.recall_topic("pizza", None)
    assert result == "no speaker to search turns for"
    mock_http_client.post.assert_not_awaited()


async def test_recall_topic_no_matches(memory_service, mock_http_client) -> None:
    mock_http_client.post.return_value = _response([])
    result = await memory_service.recall_topic("nothing", "spk-1")
    assert result == "no matching conversation turns found"


async def test_get_context_fetches_and_unwraps(memory_service, mock_http_client) -> None:
    mock_http_client.get.return_value = _response({"context": "The speaker's name is Alice."})

    result = await memory_service.get_context("spk-1", relation="works_as")

    call = mock_http_client.get.await_args
    assert call.args[0] == "http://memory/speakers/spk-1/context"
    assert call.kwargs["params"] == {"relation": "works_as"}
    assert result == "The speaker's name is Alice."


async def test_get_context_no_speaker_returns_empty(memory_service, mock_http_client) -> None:
    result = await memory_service.get_context("")
    assert result == ""
    mock_http_client.get.assert_not_awaited()


async def test_get_context_error_returns_empty(memory_service, mock_http_client) -> None:
    mock_http_client.get.side_effect = RuntimeError("boom")
    result = await memory_service.get_context("spk-1", entity="hi")
    assert result == ""
