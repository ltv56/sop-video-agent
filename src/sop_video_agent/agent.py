"""Tool-calling agent that checks one clip.

The loop is plain code: send the conversation to the model, run every tool it called,
append the results, and stop when it answers without a tool call or reaches the step
limit. The planner sees text only; tools that need the video call the vision model.
"""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from sop_video_agent.check import CheckResult, Usage, Verdict, check_rule
from sop_video_agent.grounding import Region, crop_region, parse_box, qwen_input_size, to_native
from sop_video_agent.ingest import Frame, pick_evenly, sample_frames
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import ChatClient, Message, Tool, ToolCall, VLMClient, fit

A1_PROMPT = "\n".join(
    [
        "You check one clip from a factory camera for violations of the safety rules below.",
        "You cannot see the video. The check_rule tool asks a vision model about one rule, "
        "using {frames} frames spread over the clip.",
        "The vision model often reports violations that are not there. Accept a reported "
        "violation only when its description gives concrete evidence for it; otherwise "
        "treat the rule as not violated.",
        "Check every rule once. Call report_violation for each violation you accept. "
        "When you are done, reply with one short sentence and no tool call.",
        "",
        "Rules:",
        "{rules}",
    ]
)

A2_PROMPT = "\n".join(
    [
        "You check one clip from a factory camera for violations of the safety rules below.",
        "You cannot see the video. Two tools ask a vision model about it:",
        "- check_rule: a quick first look at {frames} small frames spread over the whole clip. "
        "It often reports violations that are not there.",
        "- look: a closer look at up to {look_frames} frames at full resolution. Ask one "
        "concrete question about what is visible. You may give a time span, and a target to "
        'crop to, such as "the electrical cabinet door" or "the load on the forklift".',
        "Check every rule with check_rule. When it reports a violation, call look with a "
        "question that would confirm or rule it out before you decide. Call report_violation "
        "only when the closer look confirms the violation.",
        "You can call several tools in one turn, for example check_rule for every rule at once.",
        "When you are done, reply with one short sentence and no tool call.",
        "",
        "Rules:",
        "{rules}",
    ]
)

LOOK_PROMPT = "\n".join(
    [
        "These frames come from a factory camera clip, at {times} s.",
        "{region}",
        "Question: {question}",
        "Answer in one or two sentences. Describe only what is visible, and say so if you "
        "cannot tell.",
    ]
)

LOCATE_PROMPT = (
    "Find this in the image: {target}. Answer with JSON only: "
    '{{"bbox_2d": [x1, y1, x2, y2]}}, or {{"bbox_2d": null}} if it is not visible.'
)


@dataclass(frozen=True)
class AgentSpec:
    prompt: str
    tools: tuple[str, ...]
    look_frames: int = 6
    look_fps: float = 2.0
    max_looks: int = 0


AGENTS = {
    "a1": AgentSpec(A1_PROMPT, ("check_rule", "report_violation")),
    "a2": AgentSpec(A2_PROMPT, ("check_rule", "look", "report_violation"), max_looks=4),
}


@dataclass(frozen=True)
class Clip:
    """What the tools may look at: the video and the frames of the first look."""

    video: Path
    duration_s: float
    frames: list[Frame]
    fps: float
    max_side: int


@dataclass(frozen=True)
class ToolStep:
    name: str
    arguments: str
    result: str
    usage: Usage | None = None


@dataclass(frozen=True)
class Step:
    text: str
    tools: list[ToolStep]
    usage: Usage


@dataclass(frozen=True)
class Report:
    rule_id: str
    start_s: float | None
    end_s: float | None
    explanation: str


@dataclass(frozen=True)
class AgentResult:
    steps: list[Step]
    checks: dict[str, CheckResult]
    reports: dict[str, Report]
    stopped: str = ""


def tool_specs(rules: list[Rule], names: tuple[str, ...]) -> list[Tool]:
    rule_id = {"type": "string", "enum": [r.id for r in rules]}
    specs: dict[str, Tool] = {
        "check_rule": {
            "type": "function",
            "function": {
                "name": "check_rule",
                "description": "Ask the vision model whether one rule is violated in the clip. "
                "Returns its verdict, the time span and a one-sentence description of what it saw.",
                "parameters": {
                    "type": "object",
                    "properties": {"rule_id": rule_id},
                    "required": ["rule_id"],
                },
            },
        },
        "look": {
            "type": "function",
            "function": {
                "name": "look",
                "description": "Look closer with the vision model: frames at full resolution, "
                "optionally within a time span and cropped to a target. Returns the frame times "
                "and the model's answer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "one concrete question"},
                        "start_s": {"type": "number", "description": "start of the time span"},
                        "end_s": {"type": "number", "description": "end of the time span"},
                        "target": {"type": "string", "description": "a thing to crop to"},
                    },
                    "required": ["question"],
                },
            },
        },
        "report_violation": {
            "type": "function",
            "function": {
                "name": "report_violation",
                "description": "Record a violation you accept, with its time span and evidence.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "rule_id": rule_id,
                        "start_s": {"type": "number", "description": "start in seconds, if known"},
                        "end_s": {"type": "number", "description": "end in seconds, if known"},
                        "explanation": {"type": "string", "description": "the evidence"},
                    },
                    "required": ["rule_id", "explanation"],
                },
            },
        },
    }
    return [spec for name, spec in specs.items() if name in names]


def _num(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _text(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def sum_usage(usages: list[Usage]) -> Usage:
    return Usage(
        sum(u.prompt_tokens for u in usages),
        sum(u.completion_tokens for u in usages),
        sum(u.latency_s for u in usages),
        calls=sum(u.calls for u in usages),
    )


class ClipTools:
    """The tools of one clip. Keeps the checks, reports and looks made so far."""

    def __init__(
        self, vlm: VLMClient, rules: list[Rule], clip: Clip, prompt: str, spec: AgentSpec
    ) -> None:
        self.rules = rules
        self.clip = clip
        self.spec = spec
        self._vlm = vlm
        self._by_id = {r.id: r for r in rules}
        self._prompt = prompt
        self._dense: list[Frame] = []
        self._looks = 0
        self.checks: dict[str, CheckResult] = {}
        self.reports: dict[str, Report] = {}

    def system_prompt(self) -> str:
        listing = "\n".join(f"- {r.id}: {r.title}. {r.question}" for r in self.rules)
        return self.spec.prompt.format(
            frames=len(self.clip.frames), look_frames=self.spec.look_frames, rules=listing
        )

    def run(self, call: ToolCall) -> ToolStep:
        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            return self._error(call, "arguments are not valid JSON")
        if not isinstance(args, dict):
            return self._error(call, "arguments must be a JSON object")
        if call.name not in self.spec.tools:
            return self._error(call, f"unknown tool {call.name!r}")
        if call.name == "look":
            return self._look(call, args)
        rule = self._by_id.get(str(args.get("rule_id")))
        if rule is None:
            known = ", ".join(self._by_id)
            return self._error(call, f"unknown rule_id {args.get('rule_id')!r}; use one of {known}")
        if call.name == "check_rule":
            return self._check(call, rule)
        return self._report(call, rule, args)

    def _check(self, call: ToolCall, rule: Rule) -> ToolStep:
        usage = None
        if rule.id not in self.checks:
            self.checks[rule.id] = check_rule(
                self._vlm, rule, self.clip.frames, self.clip.fps, self._prompt
            )
            usage = self.checks[rule.id].usage
        found = self.checks[rule.id]
        v = found.verdict
        answer: dict[str, object] = {"rule_id": rule.id}
        if v.parse_error:
            answer |= {"error": "could not read the vision model's answer", "answer": found.raw}
        else:
            answer |= {"violation": v.violation, "start_s": v.start_s, "end_s": v.end_s}
            answer |= {"explanation": v.explanation}
        return ToolStep(call.name, call.arguments, json.dumps(answer), usage)

    def _report(self, call: ToolCall, rule: Rule, args: dict[str, object]) -> ToolStep:
        explanation = _text(args.get("explanation"))
        if explanation is None:
            return self._error(call, "explanation is required")
        report = Report(rule.id, _num(args.get("start_s")), _num(args.get("end_s")), explanation)
        self.reports[rule.id] = report
        return ToolStep(call.name, call.arguments, json.dumps({"recorded": rule.id}))

    def _look(self, call: ToolCall, args: dict[str, object]) -> ToolStep:
        question = _text(args.get("question"))
        if question is None:
            return self._error(call, "question is required")
        if self._looks >= self.spec.max_looks:
            return self._error(call, f"no looks left ({self.spec.max_looks} per clip)")
        self._looks += 1
        start, end = self._window(_num(args.get("start_s")), _num(args.get("end_s")))
        frames = self._frames_between(start, end)
        target = _text(args.get("target"))
        usages: list[Usage] = []
        answer: dict[str, object] = {"times_s": [round(f.t, 2) for f in frames]}
        images = [f.image for f in frames]
        region_line = ""
        if target:
            region, usage = self._locate(target, frames[len(frames) // 2])
            usages.append(usage)
            answer["target"] = target
            if region is None:
                answer["region"] = "not found; looked at whole frames"
            else:
                left, top, right, bottom = region
                answer["region"] = list(region)
                images = [np.ascontiguousarray(im[top:bottom, left:right]) for im in images]
                region_line = f"Each frame is cropped around: {target}."
        times = ", ".join(f"{f.t:.1f}" for f in frames)
        prompt = LOOK_PROMPT.format(times=times, region=region_line, question=question)
        prompt = "\n".join(line for line in prompt.split("\n") if line)
        res = self._vlm.ask(images, prompt)
        usages.append(Usage(res.prompt_tokens, res.completion_tokens, res.latency_s))
        answer["answer"] = res.text
        return ToolStep(call.name, call.arguments, json.dumps(answer), sum_usage(usages))

    def _window(self, start: float | None, end: float | None) -> tuple[float, float]:
        """The asked time span, or the whole clip when the span is missing or impossible."""
        duration = self.clip.duration_s
        if start is None or end is None or not 0 <= start < end <= duration + 0.5:
            return 0.0, duration
        if end - start < 2.0:
            mid = (start + end) / 2
            start, end = max(0.0, mid - 1.0), min(duration, mid + 1.0)
        return start, min(end, duration)

    def _frames_between(self, start: float, end: float) -> list[Frame]:
        if not self._dense:
            self._dense = sample_frames(self.clip.video, fps=self.spec.look_fps)
        inside = [f for f in self._dense if start - 1e-6 <= f.t <= end + 1e-6]
        nearest = min(self._dense, key=lambda f: abs(f.t - start))
        return pick_evenly(inside or [nearest], self.spec.look_frames)

    def _locate(self, target: str, frame: Frame) -> tuple[Region | None, Usage]:
        res = self._vlm.ask([frame.image], LOCATE_PROMPT.format(target=target))
        usage = Usage(res.prompt_tokens, res.completion_tokens, res.latency_s)
        box = parse_box(res.text)
        if box is None:
            return None, usage
        height, width = frame.image.shape[:2]
        seen = qwen_input_size(*fit(frame.image, self.clip.max_side).size)
        return crop_region(to_native(box, seen, (width, height)), width, height), usage

    def _error(self, call: ToolCall, message: str) -> ToolStep:
        return ToolStep(call.name, call.arguments, json.dumps({"error": message}))


def run_agent(chat: ChatClient, tools: ClipTools, max_steps: int) -> AgentResult:
    messages: list[Message] = [
        {"role": "system", "content": tools.system_prompt()},
        {"role": "user", "content": f"The clip is {tools.clip.duration_s:.1f} s long. Check it."},
    ]
    specs = tool_specs(tools.rules, tools.spec.tools)
    steps: list[Step] = []
    for _ in range(max_steps):
        res = chat.chat(messages, specs)
        usage = Usage(res.prompt_tokens, res.completion_tokens, res.latency_s)
        if not res.tool_calls:
            steps.append(Step(res.text, [], usage))
            return AgentResult(steps, tools.checks, tools.reports)
        messages.append(
            {
                "role": "assistant",
                "content": res.text,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": c.arguments},
                    }
                    for c in res.tool_calls
                ],
            }
        )
        done = [tools.run(c) for c in res.tool_calls]
        for c, step in zip(res.tool_calls, done, strict=True):
            messages.append({"role": "tool", "tool_call_id": c.id, "content": step.result})
        steps.append(Step(res.text, done, usage))
    return AgentResult(steps, tools.checks, tools.reports, "step limit")


def _split(total: Usage, n: int) -> list[Usage]:
    """Share one clip's usage across its n rule results, keeping the totals exact."""

    def first(x: int) -> int:
        return x - (n - 1) * (x // n)

    rest = Usage(total.prompt_tokens // n, total.completion_tokens // n, total.latency_s / n)
    rest = replace(rest, calls=total.calls / n)
    head = replace(
        rest,
        prompt_tokens=first(total.prompt_tokens),
        completion_tokens=first(total.completion_tokens),
    )
    return [head] + [rest] * (n - 1)


def agent_results(result: AgentResult, rules: list[Rule]) -> list[CheckResult]:
    usages = [s.usage for s in result.steps]
    usages += [t.usage for s in result.steps for t in s.tools if t.usage]
    out = []
    for rule, share in zip(rules, _split(sum_usage(usages), len(rules)), strict=True):
        report = result.reports.get(rule.id)
        check = result.checks.get(rule.id)
        if report:
            verdict = Verdict(True, report.start_s, report.end_s, report.explanation, False)
        elif check:
            verdict = replace(check.verdict, violation=False)
        else:
            verdict = Verdict(False, None, None, "not checked", False)
        raw = json.dumps(
            {"check": check.raw if check else None, "report": asdict(report) if report else None}
        )
        out.append(CheckResult(rule.id, verdict, share, raw))
    return out
