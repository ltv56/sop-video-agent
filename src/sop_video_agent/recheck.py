"""A second, closer look at each rule the first look flags.

No planner: every flagged rule gets one fixed yes/no question about frames at full
resolution, cropped to the part of the scene the rule is about. The flag stays when the
answer confirms it, or when the answer is neither yes nor no.
"""

import json
import re
from dataclasses import dataclass, replace

from sop_video_agent.agent import AgentSpec, Clip, ClipTools, Step, sum_usage
from sop_video_agent.check import CheckResult, Usage, Verdict
from sop_video_agent.vlm import ToolCall, VLMClient

SPAN_S = 3.0


@dataclass(frozen=True)
class Probe:
    question: str
    violation_if: bool
    target: str = ""
    span: str = "all"  # all, middle or end of the clip


# Written from dev clips. Keyed by rule id in config/rules.yaml.
RECHECKS: dict[str, dict[str, Probe]] = {
    "r1": {
        "R1": Probe(
            "Is any person walking on the grey floor between the two yellow lines of the "
            "aisle? People on the green lane, or working at a machine, do not count.",
            violation_if=True,
        ),
        "R2": Probe(
            "Is a person in a yellow high-visibility vest at the machine with the worker?",
            violation_if=False,
            target="the people working at the press machine",
        ),
        "R3": Probe(
            "Is the cabinet door open?",
            violation_if=True,
            target="the electrical cabinet door on the lower front of the press machine",
            span="end",
        ),
        "R4": Probe(
            "Does the forklift carry three or more orange crates?",
            violation_if=True,
            target="the forklift and its load",
            span="middle",
        ),
    },
}

# r1 answered "No" on 13 of 21 opened-cover clips whose left door stood wide open in the crop.
# Only R3 changes, so the other looks replay from the cache.
RECHECKS["r2"] = {
    **RECHECKS["r1"],
    "R3": Probe(
        "Is one of the cabinet doors swung open, so that the dark inside of the cabinet shows?",
        violation_if=True,
        target="the electrical cabinet door on the lower front of the press machine",
        span="end",
    ),
}

# Neither R3 question beat the first look (R3 recall 1.00 -> 0.38 with r1), so R3 keeps it.
RECHECKS["r3"] = {rid: probe for rid, probe in RECHECKS["r1"].items() if rid != "R3"}


def yes_no(text: str) -> bool | None:
    words: list[str] = re.findall(r"[a-z]+", text.lower())
    if words and words[0] in ("yes", "no"):
        return words[0] == "yes"
    return None


def _span(span: str, duration: float) -> dict[str, float]:
    if span == "end":
        return {"start_s": max(0.0, duration - SPAN_S), "end_s": duration}
    if span == "middle":
        mid = duration / 2
        return {"start_s": max(0.0, mid - SPAN_S / 2), "end_s": min(duration, mid + SPAN_S / 2)}
    return {}


def recheck(
    vlm: VLMClient, clip: Clip, results: list[CheckResult], probes: dict[str, Probe]
) -> tuple[list[CheckResult], list[Step]]:
    tools = ClipTools(vlm, [], clip, "", AgentSpec("", ("look",), max_looks=len(probes)))
    out: list[CheckResult] = []
    trace: list[Step] = []
    for res in results:
        probe = probes.get(res.rule_id)
        if probe is None or not res.verdict.violation:
            out.append(res)
            continue
        args: dict[str, object] = {
            "question": f"{probe.question} Start your answer with yes or no.",
            **_span(probe.span, clip.duration_s),
        }
        if probe.target:
            args["target"] = probe.target
        step = tools.run(ToolCall(f"recheck-{res.rule_id}", "look", json.dumps(args)))
        trace.append(Step(f"second look at {res.rule_id}", [step], Usage(0, 0, 0.0, calls=0)))
        answer = str(json.loads(step.result).get("answer", ""))
        said = yes_no(answer)
        verdict = res.verdict
        if said is not None and said != probe.violation_if:
            verdict = Verdict(False, None, None, f"second look: {answer}", False)
        usage = sum_usage([res.usage, step.usage] if step.usage else [res.usage])
        raw = json.dumps({"check": res.raw, "recheck": answer})
        out.append(replace(res, verdict=verdict, usage=usage, raw=raw))
    return out, trace
