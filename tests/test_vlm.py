import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from sop_video_agent.cache import CachedChat, CachedVLM, ReplayMiss, VLMCache
from sop_video_agent.vlm import ChatResponse, OpenAICompatClient, ToolCall, VLMResponse

IMG = np.zeros((8, 8, 3), np.uint8)


class CountingVLM:
    model = "fake"
    params: dict[str, object] = {"temperature": 0.0}

    def __init__(self) -> None:
        self.calls = 0

    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        self.calls += 1
        return VLMResponse(
            text=f"answer {self.calls}", prompt_tokens=10, completion_tokens=2, latency_s=0.5
        )


def test_record_calls_once_per_key(tmp_path: Path) -> None:
    inner = CountingVLM()
    vlm = CachedVLM(inner, VLMCache(tmp_path / "c.sqlite"), mode="record")
    first = vlm.ask([IMG], "q")
    second = vlm.ask([IMG], "q")
    assert inner.calls == 1
    assert first == second
    vlm.ask([IMG], "other")
    assert inner.calls == 2


def test_replay_returns_recorded_and_never_calls(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    CachedVLM(CountingVLM(), VLMCache(path), mode="record").ask([IMG], "q")
    inner = CountingVLM()
    replay = CachedVLM(inner, VLMCache(path), mode="replay")
    assert replay.ask([IMG], "q").text == "answer 1"
    assert inner.calls == 0
    with pytest.raises(ReplayMiss):
        replay.ask([IMG], "never seen")


def test_key_depends_on_params(tmp_path: Path) -> None:
    a, b = CountingVLM(), CountingVLM()
    b.params = {"temperature": 1.0}
    cache = VLMCache(tmp_path / "c.sqlite")
    CachedVLM(a, cache, mode="record").ask([IMG], "q")
    CachedVLM(b, cache, mode="record").ask([IMG], "q")
    assert (a.calls, b.calls) == (1, 1)


def test_key_depends_on_image_content(tmp_path: Path) -> None:
    inner = CountingVLM()
    vlm = CachedVLM(inner, VLMCache(tmp_path / "c.sqlite"), mode="record")
    vlm.ask([IMG], "q")
    vlm.ask([IMG + 1], "q")
    assert inner.calls == 2


def test_openai_compat_client_parses_response() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "yes, at 3s"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 7},
            },
        )

    client = OpenAICompatClient(
        base_url="http://x/v1",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(handler),
    )
    res = client.ask([IMG, IMG], "is there a violation?")
    assert res.text == "yes, at 3s"
    assert (res.prompt_tokens, res.completion_tokens) == (120, 7)
    assert res.latency_s >= 0
    body = seen["body"]
    assert isinstance(body, dict)
    content = body["messages"][0]["content"]
    assert [c["type"] for c in content] == ["image_url", "image_url", "text"]
    assert content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert seen["auth"] == "Bearer k"


def test_max_side_resizes_and_only_changes_cache_params_when_not_default() -> None:
    from sop_video_agent.vlm import to_data_url

    big = np.zeros((1080, 1920, 3), np.uint8)
    small = to_data_url(big, max_side=320)
    large = to_data_url(big, max_side=1024)
    assert len(small) < len(large)
    default = OpenAICompatClient("http://x/v1", "m")
    custom = OpenAICompatClient("http://x/v1", "m", max_side=1024)
    assert "max_side" not in default.params
    assert custom.params["max_side"] == 1024


def test_cache_merge_adds_new_answers_and_keeps_ours_on_conflict(tmp_path: Path) -> None:
    from sop_video_agent.cache import VLMCache

    ours, theirs = VLMCache(tmp_path / "ours.sqlite"), VLMCache(tmp_path / "theirs.sqlite")
    ours.put("same", VLMResponse("a", 1, 1, 1.0))
    theirs.put("same", VLMResponse("a", 1, 1, 2.0))
    ours.put("clash", VLMResponse("ours", 1, 1, 1.0))
    theirs.put("clash", VLMResponse("theirs", 1, 1, 1.0))
    theirs.put("new", VLMResponse("n", 1, 1, 1.0))

    stats = ours.merge_from(tmp_path / "theirs.sqlite")
    assert (stats.added, stats.same, stats.conflicts) == (1, 1, ["clash"])
    assert ours.get("new") == VLMResponse("n", 1, 1, 1.0)
    clash = ours.get("clash")
    assert clash is not None and clash.text == "ours"


def test_cassette_holds_only_the_answers_that_were_read(tmp_path: Path) -> None:
    from sop_video_agent.cache import VLMCache, open_cache, save_cassette

    store = VLMCache(tmp_path / "c.sqlite")
    for key in ("b", "a", "unused"):
        store.put(key, VLMResponse(key, 1, 1, 0.5))
    store.get("b")
    store.get("a")
    store.get("missing")

    tape = tmp_path / "run.jsonl"
    assert save_cassette(store, tape) == 2
    first = tape.read_bytes()
    assert [line.split('"key": ')[1][:3] for line in first.decode().splitlines()] == ['"a"', '"b"']
    save_cassette(store, tape)
    assert tape.read_bytes() == first

    replay = open_cache(tape)
    assert replay.get("a") == VLMResponse("a", 1, 1, 0.5)
    assert replay.get("unused") is None


def test_cassette_with_a_key_twice_is_refused(tmp_path: Path) -> None:
    from sop_video_agent.cache import open_cache

    tape = tmp_path / "run.jsonl"
    line = '{"key": "a", "response": {"text": "x", "input_tokens": 1, "output_tokens": 1}}\n'
    tape.write_text(line * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        open_cache(tape)


TOOLS = [{"type": "function", "function": {"name": "check_rule", "parameters": {}}}]
MESSAGES = [{"role": "user", "content": "check the clip"}]


def test_chat_sends_tools_and_reads_tool_calls() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        function = {"name": "check_rule", "arguments": '{"rule_id": "R1"}'}
        call = {"id": "c1", "type": "function", "function": function}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        usage = {"prompt_tokens": 30, "completion_tokens": 7}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": usage})

    client = OpenAICompatClient("http://x/v1", "m", transport=httpx.MockTransport(handler))
    res = client.chat(MESSAGES, TOOLS)
    assert seen["tools"] == TOOLS and seen["messages"] == MESSAGES
    assert res.text == ""
    assert res.tool_calls == [ToolCall("c1", "check_rule", '{"rule_id": "R1"}')]
    assert (res.prompt_tokens, res.completion_tokens) == (30, 7)


class CountingChat:
    model = "fake"
    params: dict[str, object] = {"temperature": 0.0}

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatResponse:
        self.calls += 1
        return ChatResponse("ok", [ToolCall("c", "check_rule", "{}")], 10, 2, 0.5)


def test_cached_chat_records_then_replays(tmp_path: Path) -> None:
    path = tmp_path / "c.sqlite"
    inner = CountingChat()
    recorder = CachedChat(inner, VLMCache(path), mode="record")
    first = recorder.chat(MESSAGES, TOOLS)
    assert recorder.chat(MESSAGES, TOOLS) == first
    assert (inner.calls, recorder.model_calls, recorder.cache_hits) == (1, 1, 1)

    replay = CachedChat(CountingChat(), VLMCache(path), mode="replay")
    assert replay.chat(MESSAGES, TOOLS) == first
    with pytest.raises(ReplayMiss):
        replay.chat(MESSAGES, [])
    with pytest.raises(ReplayMiss):
        replay.chat([*MESSAGES, {"role": "user", "content": "again"}], TOOLS)


class SlowRandomChat(CountingChat):
    """Like vLLM: every reply carries a fresh tool-call id, and replies take a while."""

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ChatResponse:
        import time

        self.calls += 1
        call_id = f"chatcmpl-tool-{self.calls}"
        time.sleep(0.2)
        return ChatResponse("", [ToolCall(call_id, "check_rule", "{}")], 10, 2, 0.5)


class SlowRandomVLM(CountingVLM):
    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        import time

        time.sleep(0.2)
        return super().ask(images, prompt)


def test_same_request_at_the_same_time_is_asked_once(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    store = VLMCache(tmp_path / "c.sqlite")
    inner = SlowRandomChat()
    chat = CachedChat(inner, store, mode="record")
    with ThreadPoolExecutor(4) as pool:
        replies = list(pool.map(lambda _: chat.chat(MESSAGES, TOOLS), range(4)))
    assert inner.calls == 1
    assert all(r == replies[0] for r in replies)
    assert (chat.model_calls, chat.cache_hits) == (1, 3)

    vlm_inner = SlowRandomVLM()
    vlm = CachedVLM(vlm_inner, store, mode="record")
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda _: vlm.ask([IMG], "q"), range(4)))
    assert vlm_inner.calls == 1
    assert all(a == answers[0] for a in answers)
