from pathlib import Path

import numpy as np

from sop_video_agent.check import Verdict, check_rule, clip_frames, parse_verdict
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import VLMResponse

RULE = Rule(id="R4", title="t", question="Is a forklift overloaded?", labels=["x"])


def test_parse_plain_json() -> None:
    v = parse_verdict(
        '{"violation": true, "start_s": 2.0, "end_s": 4.5, "explanation": "3 blocks"}'
    )
    assert v == Verdict(True, 2.0, 4.5, "3 blocks", parse_error=False)


def test_parse_json_inside_prose_and_fences() -> None:
    text = 'Sure.\n```json\n{"violation": false, "explanation": "none"}\n```\nDone.'
    v = parse_verdict(text)
    assert v.violation is False
    assert v.start_s is None
    assert not v.parse_error


def test_parse_garbage_is_flagged_not_violation() -> None:
    v = parse_verdict("I cannot tell")
    assert v.violation is False
    assert v.parse_error


def test_parse_thinking_block_is_ignored() -> None:
    text = '<think>maybe {"violation": true}</think>{"violation": false, "explanation": "ok"}'
    assert parse_verdict(text).violation is False


class FakeVLM:
    model = "fake"
    params: dict[str, object] = {}

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.n_images: list[int] = []

    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        self.prompts.append(prompt)
        self.n_images.append(len(images))
        return VLMResponse('{"violation": true, "start_s": 1, "end_s": 2}', 100, 10, 0.2)


def test_check_rule_samples_frames_and_uses_question(sample_video: Path) -> None:
    vlm = FakeVLM()
    result = check_rule(vlm, RULE, clip_frames(sample_video, 1.0, 4), fps=1.0)
    assert result.verdict.violation is True
    assert vlm.n_images == [4]
    assert "Is a forklift overloaded?" in vlm.prompts[0]
    assert result.usage.prompt_tokens == 100


def test_prompt_versions_differ_and_include_the_question() -> None:
    from sop_video_agent.check import render_prompt

    v1 = render_prompt("v1", RULE, fps=1.0)
    v2 = render_prompt("v2", RULE, fps=1.0)
    assert v1 != v2
    assert "Is a forklift overloaded?" in v1 and "Is a forklift overloaded?" in v2
    assert "unsure" in v2.lower()


def test_unknown_prompt_version_is_rejected() -> None:
    import pytest

    from sop_video_agent.check import render_prompt

    with pytest.raises(KeyError):
        render_prompt("v99", RULE, fps=1.0)


def test_check_rule_uses_requested_prompt_version(sample_video: Path) -> None:
    vlm = FakeVLM()
    check_rule(vlm, RULE, clip_frames(sample_video, 1.0, 2), fps=1.0, prompt_version="v2")
    assert "unsure" in vlm.prompts[0].lower()


RULES2 = [
    Rule(id="R1", title="walkway", question="walkway?", labels=["x"]),
    Rule(id="R4", title="overload", question="overload?", labels=["y"]),
]


def test_parse_multi_returns_one_verdict_per_rule() -> None:
    from sop_video_agent.check import parse_multi

    text = (
        '<think>x</think>```json\n{"R1": {"explanation": "a", "violation": false},'
        ' "R4": {"explanation": "b", "violation": true, "start_s": 1, "end_s": 2}}\n```'
    )
    out = parse_multi(text, ["R1", "R4"])
    assert out["R1"].violation is False
    assert out["R4"] == Verdict(True, 1.0, 2.0, "b", parse_error=False)


def test_parse_multi_flags_missing_rules() -> None:
    from sop_video_agent.check import parse_multi

    out = parse_multi('{"R1": {"violation": true, "explanation": "a"}}', ["R1", "R4"])
    assert out["R1"].violation is True
    assert out["R4"].parse_error and not out["R4"].violation
    assert all(v.parse_error for v in parse_multi("nope", ["R1"]).values())


class MultiVLM(FakeVLM):
    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        self.prompts.append(prompt)
        self.n_images.append(len(images))
        body = '{"R1": {"violation": false, "explanation": ""}, "R4": {"violation": true}}'
        return VLMResponse(body, 400, 40, 8.0)


def test_check_all_makes_one_call_and_splits_usage(sample_video: Path) -> None:
    from sop_video_agent.check import check_all

    vlm = MultiVLM()
    results = check_all(vlm, RULES2, clip_frames(sample_video, 1.0, 4), fps=1.0)
    assert len(vlm.prompts) == 1
    assert "walkway?" in vlm.prompts[0] and "overload?" in vlm.prompts[0]
    assert [r.rule_id for r in results] == ["R1", "R4"]
    assert [r.verdict.violation for r in results] == [False, True]
    assert sum(r.usage.calls for r in results) == 1.0
    assert sum(r.usage.latency_s for r in results) == 8.0
    assert sum(r.usage.prompt_tokens for r in results) == 400


def test_v3_prompt_includes_hint_only_when_present() -> None:
    from sop_video_agent.check import render_prompt

    with_hint = Rule(id="R1", title="t", question="q?", labels=["x"], hint="count the crates")
    assert "count the crates" in render_prompt("v3", with_hint, fps=1.0)
    assert "Hint" not in render_prompt("v3", RULE, fps=1.0)


def test_ask_all_prompt_lists_hints(sample_video: Path) -> None:
    from sop_video_agent.check import check_all

    rules = [Rule(id="R1", title="w", question="walkway?", labels=["x"], hint="green lane")]
    vlm = MultiVLM()
    check_all(vlm, rules, clip_frames(sample_video, 1.0, 2), fps=1.0)
    assert "green lane" in vlm.prompts[0]
