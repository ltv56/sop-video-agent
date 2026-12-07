import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sop_video_agent.agent import AGENTS, Clip, ClipTools, agent_results, run_agent, tool_specs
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


def clip_tools(
    vlm: Any, version: str = "a1", video: Path = Path("unused.mp4"), duration: float = 9.5
) -> ClipTools:
    clip = Clip(video, duration, FRAMES, fps=1.0, max_side=640)
    return ClipTools(vlm, RULES, clip, "v1", AGENTS[version])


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
    result = run_agent(chat, clip_tools(vlm), 8)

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
    result = run_agent(chat, clip_tools(vlm), 3)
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
    result = run_agent(chat, clip_tools(FlagEverything()), 4)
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


class LookVLM:
    """Answers grounding prompts with a box (or none) and other prompts with a sentence."""

    model = "vlm"
    params: dict[str, object] = {}

    def __init__(self, box: str = "[154, 84, 231, 126]") -> None:
        self.box = box
        self.asked: list[tuple[list[tuple[int, ...]], str]] = []

    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        self.asked.append(([im.shape for im in images], prompt))
        if "bbox_2d" in prompt:
            text = '```json\n[{"bbox_2d": ' + self.box + ', "label": "door"}]\n```'
            return VLMResponse(text, 300, 20, 1.0)
        if "violation" in prompt:
            return FlagEverything().ask(images, prompt)
        return VLMResponse("The door is closed.", 500, 8, 2.0)


def test_look_crops_to_the_target_at_full_resolution(wide_video: Path) -> None:
    vlm = LookVLM()
    tools = clip_tools(vlm, "a2", wide_video, 5.0)
    step = tools.run(call("look", question="Is the door open?", target="cabinet door"))
    found = json.loads(step.result)
    assert found["region"] == [88, 0, 312, 180]
    assert found["times_s"] == [0.0, 0.5, 1.5, 2.5, 3.0, 4.0]
    assert found["answer"] == "The door is closed."
    assert vlm.asked[0][0] == [(180, 320, 3)]
    shapes, prompt = vlm.asked[1]
    assert shapes == [(180, 224, 3)] * 6
    assert "cropped around: cabinet door" in prompt
    assert "Question: Is the door open?" in prompt
    assert step.usage is not None
    assert (step.usage.calls, step.usage.prompt_tokens) == (2, 800)


def test_look_falls_back_to_whole_frames_and_keeps_times_inside_the_clip(
    wide_video: Path,
) -> None:
    vlm = LookVLM(box="null")
    tools = clip_tools(vlm, "a2", wide_video, 5.0)
    step = tools.run(call("look", question="Off the lane?", start_s=24, end_s=36, target="worker"))
    found = json.loads(step.result)
    assert found["region"] == "not found; looked at whole frames"
    assert all(0 <= t <= 5 for t in found["times_s"])
    assert vlm.asked[1][0] == [(180, 320, 3)] * 6

    short = json.loads(tools.run(call("look", question="?", start_s=1, end_s=2)).result)
    assert short["times_s"] == pytest.approx([0.5, 1.0, 1.5, 2.0, 2.5])


def test_looks_are_limited_per_clip(wide_video: Path) -> None:
    tools = clip_tools(LookVLM(), "a2", wide_video, 5.0)
    for _ in range(AGENTS["a2"].max_looks):
        assert "answer" in json.loads(tools.run(call("look", question="?")).result)
    assert "no looks left" in json.loads(tools.run(call("look", question="?")).result)["error"]
    assert "question" in json.loads(tools.run(call("look")).result)["error"]


def test_a1_keeps_its_two_tools() -> None:
    names = [t["function"]["name"] for t in tool_specs(RULES, AGENTS["a1"].tools)]
    assert names == ["check_rule", "report_violation"]
    step = clip_tools(FlagEverything()).run(call("look", question="?"))
    assert "unknown tool" in json.loads(step.result)["error"]


def test_a2_confirms_a_violation_with_a_closer_look(wide_video: Path) -> None:
    chat = ScriptedChat(
        [call("check_rule", rule_id="R4")],
        [call("look", question="How many crates?", target="forklift load")],
        [call("report_violation", rule_id="R4", explanation="three crates seen up close")],
    )
    vlm = LookVLM()
    result = run_agent(chat, clip_tools(vlm, "a2", wide_video, 5.0), 8)
    assert "several tools in one turn" in chat.seen[0][0]["content"]
    r1, r4 = agent_results(result, RULES)
    assert r4.verdict.violation and not r1.verdict.violation
    assert sum(r.usage.calls for r in (r1, r4)) == 4 + 1 + 2


class VerdictChat(ScriptedChat):
    """A ScriptedChat that answers the final-verdict question with fixed text."""

    def __init__(self, verdict: str, *turns: list[ToolCall]) -> None:
        super().__init__(*turns)
        self.verdict = verdict

    def chat(self, messages: list[Message], tools: list[Tool]) -> ChatResponse:
        if "Final verdict" in str(messages[-1]["content"]):
            self.seen.append(json.loads(json.dumps(messages)))
            return ChatResponse(self.verdict, [], 30, 6, 0.5)
        return super().chat(messages, tools)


def test_a3_final_verdict_decides(wide_video: Path) -> None:
    chat = VerdictChat(
        '```json\n{"R1": false, "R4": true}\n```',
        [call("check_rule", rule_id="R1"), call("check_rule", rule_id="R4")],
        [call("look", question="Off the lane?"), call("look", question="How many crates?")],
    )
    result = run_agent(chat, clip_tools(LookVLM(), "a3", wide_video, 5.0), 8)
    texts = [s.text for s in result.steps]
    assert texts[-2:] == ["asked for the final verdict", '```json\n{"R1": false, "R4": true}\n```']
    assert not any("look closer" in t for t in texts)
    assert [t["function"]["name"] for t in tool_specs(RULES, AGENTS["a3"].tools)] == [
        "check_rule",
        "look",
    ]
    r1, r4 = agent_results(result, RULES)
    assert r4.verdict.violation and not r1.verdict.violation
    assert r1.verdict.explanation == "final verdict: not violated"
    assert r4.verdict.explanation == "three crates"


def test_a3_is_reminded_once_to_look_at_flags(wide_video: Path) -> None:
    chat = VerdictChat(
        '{"R1": true}',
        [call("check_rule", rule_id="R1"), call("check_rule", rule_id="R4")],
        [],
        [call("look", question="Off the lane?")],
        [],
    )
    result = run_agent(chat, clip_tools(LookVLM(), "a3", wide_video, 5.0), 8)
    reminders = [s.text for s in result.steps if "look closer" in s.text]
    assert reminders == ["asked to look closer at R1, R4"]
    asked = [m["content"] for m in chat.seen[-1] if m["role"] == "user"]
    assert any("check_rule flagged R1, R4" in a for a in asked)
    r1, r4 = agent_results(result, RULES)
    assert r1.verdict.violation and r4.verdict.violation


def test_a3_keeps_the_first_look_when_the_verdict_is_unreadable(wide_video: Path) -> None:
    chat = VerdictChat("Both look fine.", *([call("check_rule", rule_id="R1")],) * 10)
    result = run_agent(chat, clip_tools(LookVLM(), "a3", wide_video, 5.0), 3)
    assert result.stopped == "step limit"
    assert result.steps[-2].text == "asked for the final verdict"
    r1, r4 = agent_results(result, RULES)
    assert r1.verdict.violation
    assert r4.verdict.explanation == "not checked" and not r4.verdict.violation
