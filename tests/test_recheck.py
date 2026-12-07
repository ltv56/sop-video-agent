import json
from pathlib import Path

import numpy as np
import pytest

from sop_video_agent.agent import Clip
from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.check import CheckResult, check_rule
from sop_video_agent.ingest import Frame
from sop_video_agent.pipeline import RunConfig, load_run, run_pipeline, save_run
from sop_video_agent.recheck import RECHECKS, Probe, recheck, yes_no
from sop_video_agent.report import render_report, render_trace
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import VLMResponse

RULES = [
    Rule(id="R1", title="walkway", question="walkway?", labels=["Safe Walkway Violation"]),
    Rule(id="R4", title="overload", question="overload?", labels=["Carrying Overload"]),
]
PROBES = {
    "R1": Probe("Anyone on the grey floor?", violation_if=True),
    "R4": Probe("Three or more crates?", violation_if=True, target="forklift load", span="end"),
}


class SecondLook:
    """Flags every rule at first, then answers each closer look from a script."""

    model = "vlm"
    params: dict[str, object] = {}

    def __init__(self, answers: dict[str, str], flag: bool = True) -> None:
        self.answers = answers
        self.flag = flag
        self.asked: list[tuple[list[tuple[int, ...]], str]] = []

    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        self.asked.append(([im.shape for im in images], prompt))
        if "bbox_2d" in prompt:
            return VLMResponse('{"bbox_2d": [154, 84, 231, 126]}', 300, 20, 1.0)
        for question, answer in self.answers.items():
            if question in prompt:
                return VLMResponse(answer, 500, 8, 2.0)
        first = {"violation": self.flag, "start_s": 1, "end_s": 2, "explanation": "seen"}
        return VLMResponse(json.dumps(first), 100, 10, 2.0)


def first_look(vlm: SecondLook, video: Path) -> tuple[Clip, list[CheckResult]]:
    frames = [Frame(float(t), np.zeros((8, 8, 3), np.uint8)) for t in range(3)]
    clip = Clip(video, 5.0, frames, fps=1.0, max_side=640)
    return clip, [check_rule(vlm, rule, frames, 1.0, "v1") for rule in RULES]


def test_a_flag_stays_only_when_the_closer_look_confirms_it(wide_video: Path) -> None:
    vlm = SecondLook({"Anyone on the grey floor?": "Yes, a man.", "Three or more": "No, two."})
    clip, results = first_look(vlm, wide_video)
    kept, trace = recheck(vlm, clip, results, PROBES)

    r1, r4 = kept
    assert r1.verdict == results[0].verdict
    assert not r4.verdict.violation
    assert r4.verdict.explanation == "second look: No, two."
    assert json.loads(r4.raw) == {"check": results[1].raw, "recheck": "No, two."}
    assert [t.name for s in trace for t in s.tools] == ["look", "look"]
    assert r4.usage.calls == 1 + 2
    assert r4.usage.prompt_tokens == 100 + 300 + 500

    shapes, prompt = vlm.asked[-1]
    assert shapes == [(180, 224, 3)] * 6
    assert "Three or more crates? Start your answer with yes or no." in prompt
    times = json.loads(trace[1].tools[0].result)["times_s"]
    assert min(times) >= 2.0


def test_unclear_answers_keep_the_flag_and_clear_rules_are_not_looked_at(
    wide_video: Path,
) -> None:
    vlm = SecondLook({"Anyone": "I cannot tell.", "Three or more": "No."})
    clip, results = first_look(vlm, wide_video)
    kept, trace = recheck(vlm, clip, results, {"R1": PROBES["R1"]})
    assert [r.verdict for r in kept] == [r.verdict for r in results]
    assert len(trace) == 1

    calm = SecondLook({}, flag=False)
    clip, results = first_look(calm, wide_video)
    asked = len(calm.asked)
    assert recheck(calm, clip, results, PROBES) == (results, [])
    assert len(calm.asked) == asked


@pytest.mark.parametrize(
    ("text", "said"),
    [("Yes, the door is open.", True), ("no.", False), ("**No**, closed", False), ("Maybe", None)],
)
def test_yes_no_reads_the_first_word(text: str, said: bool | None) -> None:
    assert yes_no(text) is said


def test_every_probe_names_a_known_rule() -> None:
    from sop_video_agent.rules import load_rules

    ids = {r.id for r in load_rules(Path(__file__).parent.parent / "config" / "rules.yaml")}
    for probes in RECHECKS.values():
        assert set(probes) <= ids


def test_r2_changes_only_the_r3_probe_so_other_looks_come_from_the_cache() -> None:
    r1, r2 = RECHECKS["r1"], RECHECKS["r2"]
    assert r1.keys() == r2.keys()
    assert [rid for rid in r1 if r1[rid] != r2[rid]] == ["R3"]


def test_r3_keeps_the_first_look_for_r3_and_reuses_the_other_r1_looks() -> None:
    r1, r3 = RECHECKS["r1"], RECHECKS["r3"]
    assert "R3" not in r3
    assert r3 == {rid: probe for rid, probe in r1.items() if rid != "R3"}


def test_a_recheck_run_keeps_its_trace_and_says_so_in_the_report(wide_video: Path) -> None:
    from sop_video_agent import recheck as module

    labels = [ClipLabel("u", wide_video.name, "test", "Carrying Overload", "R4", True)]
    config = RunConfig(model="m", fps=1.0, max_frames=3, split="test", recheck="r1")
    vlm = SecondLook({"forklift": "No, two crates."})
    probes = {"R4": Probe("How about the forklift?", violation_if=True, target="forklift")}
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(module.RECHECKS, "r1", probes)
        run = run_pipeline(labels, RULES, vlm, wide_video.parent, config)

    r1, r4 = run.clips[0].results
    assert r1.verdict.violation and not r4.verdict.violation
    plain = RunConfig(model="m", fps=1.0, max_frames=3, split="test")
    assert run.config.digest() != plain.digest()
    assert "- recheck `r1`: 1 flag looked at again, 1 dropped" in render_report(run, boot_n=20)
    assert "look(" in render_trace(run, "u")
    path = wide_video.parent / "run.json"
    save_run(run, path)
    assert load_run(path) == run
