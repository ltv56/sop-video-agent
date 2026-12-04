import json
from pathlib import Path
from typing import Any

import numpy as np

from sop_video_agent.agent import ClipTools, agent_results, run_agent
from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.cache import CachedChat, CachedVLM, VLMCache
from sop_video_agent.ingest import Frame
from sop_video_agent.pipeline import RunConfig, load_run, run_pipeline, save_run, verify_run
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import ChatResponse, Message, Tool, ToolCall, VLMResponse

RULES = [
    Rule(id="R1", title="walkway", question="walkway?", labels=["Safe Walkway Violation"]),
    Rule(id="R4", title="overload", question="overload?", labels=["Carrying Overload"]),
]
FRAMES = [Frame(float(t), np.zeros((8, 8, 3), np.uint8)) for t in range(3)]


class FlagEverything:
    model = "vlm"
    params: dict[str, object] = {}

    def __init__(self) -> None:
        self.calls = 0

    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        self.calls += 1
        answer = {"violation": True, "start_s": 1, "end_s": 2, "explanation": "three crates"}
        return VLMResponse(json.dumps(answer), 100, 10, 2.0)


def call(name: str, **args: object) -> ToolCall:
    return ToolCall(f"{name}-{len(args)}", name, json.dumps(args))


class ScriptedChat:
    """Answers by turn number, so the same conversation always gets the same reply."""

    model = "planner"
    params: dict[str, object] = {}

    def __init__(self, *turns: list[ToolCall]) -> None:
        self.turns = turns
        self.seen: list[list[Message]] = []

    def chat(self, messages: list[Message], tools: list[Tool]) -> ChatResponse:
        self.seen.append(json.loads(json.dumps(messages)))
        turn = sum(m["role"] == "assistant" for m in messages)
        calls = self.turns[turn] if turn < len(self.turns) else []
        return ChatResponse("" if calls else "done", calls, 40, 4, 1.0)


def test_agent_reports_only_what_it_accepts() -> None:
    chat = ScriptedChat(
        [call("check_rule", rule_id="R1"), call("check_rule", rule_id="R4")],
        [call("report_violation", rule_id="R4", start_s=1, end_s=2, explanation="three crates")],
    )
    vlm = FlagEverything()
    result = run_agent(chat, ClipTools(vlm, RULES, FRAMES, 1.0, "v1"), RULES, "a1", 9.5, 8)

    assert (len(result.steps), result.stopped, vlm.calls) == (3, "", 2)
    assert result.steps[0].tools[0].name == "check_rule"
    replies = [m for m in chat.seen[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in replies] == ["check_rule-1", "check_rule-1"]
    assert json.loads(replies[0]["content"])["violation"] is True

    r1, r4 = agent_results(result, RULES)
    assert not r1.verdict.violation and r4.verdict.violation
    assert r4.verdict.explanation == "three crates"
    assert sum(r.usage.prompt_tokens for r in (r1, r4)) == 3 * 40 + 2 * 100
    assert sum(r.usage.calls for r in (r1, r4)) == 5


def test_agent_stops_at_the_step_limit_and_checks_a_rule_once() -> None:
    chat = ScriptedChat(*([call("check_rule", rule_id="R1")],) * 10)
    vlm = FlagEverything()
    result = run_agent(chat, ClipTools(vlm, RULES, FRAMES, 1.0, "v1"), RULES, "a1", 9.5, 3)
    assert (len(result.steps), result.stopped, vlm.calls) == (3, "step limit", 1)
    assert not any(r.verdict.violation for r in agent_results(result, RULES))


def test_agent_gets_an_error_back_for_a_bad_tool_call() -> None:
    bad = [
        ToolCall("a", "zoom", "{}"),
        ToolCall("b", "check_rule", "{not json"),
        call("check_rule", rule_id="R9"),
        call("report_violation", rule_id="R1"),
    ]
    chat = ScriptedChat(bad)
    result = run_agent(
        chat, ClipTools(FlagEverything(), RULES, FRAMES, 1.0, "v1"), RULES, "a1", 1, 4
    )
    errors = [json.loads(t.result) for t in result.steps[0].tools]
    assert all("error" in e for e in errors)
    assert result.stopped == ""
    assert not any(r.verdict.violation for r in agent_results(result, RULES))


def clips(video: Path) -> list[ClipLabel]:
    return [ClipLabel("u", video.name, "test", "Carrying Overload", "R4", True)]


def agent_config() -> RunConfig:
    return RunConfig(model="m", fps=1.0, max_frames=3, split="test", agent="a1", max_steps=4)


def test_agent_run_saves_its_trace(sample_video: Path, tmp_path: Path) -> None:
    chat = ScriptedChat([call("check_rule", rule_id="R4")])
    run = run_pipeline(
        clips(sample_video), RULES, FlagEverything(), sample_video.parent, agent_config(), chat=chat
    )
    assert run.clips[0].trace[0].tools[0].name == "check_rule"
    save_run(run, tmp_path / "run.json")
    assert load_run(tmp_path / "run.json") == run
    plain = RunConfig(model="m", fps=1.0, max_frames=3, split="test")
    assert run.config.digest() != plain.digest()


def test_pipeline_run_ids_ignore_the_agent_settings() -> None:
    stored = Path(__file__).parent.parent / "results" / "ac4903320342.json"
    config = json.loads(stored.read_text(encoding="utf-8"))["config"]
    assert RunConfig(**config).digest() == "ac4903320342"


def test_verify_replays_an_agent_run(sample_video: Path, tmp_path: Path) -> None:
    cache = VLMCache(tmp_path / "c.sqlite")
    script = (
        [call("check_rule", rule_id="R4")],
        [call("report_violation", rule_id="R4", explanation="x")],
    )

    def tools(mode: Any) -> tuple[CachedVLM, CachedChat]:
        return CachedVLM(FlagEverything(), cache, mode), CachedChat(
            ScriptedChat(*script), cache, mode
        )

    vlm, chat = tools("record")
    run = run_pipeline(
        clips(sample_video), RULES, vlm, sample_video.parent, agent_config(), chat=chat
    )
    assert run.clips[0].results[1].verdict.violation
    vlm, chat = tools("replay")
    assert verify_run(run, RULES, vlm, sample_video.parent, chat=chat) == []


def test_report_describes_the_agent(sample_video: Path) -> None:
    from sop_video_agent.report import render_report

    chat = ScriptedChat([call("check_rule", rule_id="R4")])
    run = run_pipeline(
        clips(sample_video), RULES, FlagEverything(), sample_video.parent, agent_config(), chat=chat
    )
    text = render_report(run, boot_n=20)
    assert (
        "- agent `a1`: at most 4 steps per clip, 2.0 on average, 0 clips stopped at the limit"
        in text
    )
