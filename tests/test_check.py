from pathlib import Path

import numpy as np

from sop_video_agent.check import Verdict, check_rule, parse_verdict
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
    result = check_rule(vlm, RULE, sample_video, fps=1.0, max_frames=4)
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
    check_rule(vlm, RULE, sample_video, fps=1.0, max_frames=2, prompt_version="v2")
    assert "unsure" in vlm.prompts[0].lower()
