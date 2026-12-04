"""Tool-calling agent that checks one clip.

The loop is plain code: send the conversation to the model, run every tool it called,
append the results, and stop when it answers without a tool call or reaches the step
limit. The planner sees text only; tools that need the video call the vision model.
"""

import json
from dataclasses import asdict, dataclass, replace

from sop_video_agent.check import CheckResult, Usage, Verdict, check_rule
from sop_video_agent.ingest import Frame
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import ChatClient, Message, Tool, ToolCall, VLMClient

AGENT_PROMPTS = {
    "a1": "\n".join(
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
}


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


def tool_specs(rules: list[Rule]) -> list[Tool]:
    rule_id = {"type": "string", "enum": [r.id for r in rules]}
    return [
        {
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
        {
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
    ]


def system_prompt(version: str, rules: list[Rule], frames: int) -> str:
    listing = "\n".join(f"- {r.id}: {r.title}. {r.question}" for r in rules)
    return AGENT_PROMPTS[version].format(frames=frames, rules=listing)


def _num(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


class ClipTools:
    """The tools of one clip. Keeps the checks and reports made so far."""

    def __init__(
        self, vlm: VLMClient, rules: list[Rule], frames: list[Frame], fps: float, prompt: str
    ) -> None:
        self._vlm = vlm
        self._rules = {r.id: r for r in rules}
        self._frames = frames
        self._fps = fps
        self._prompt = prompt
        self.checks: dict[str, CheckResult] = {}
        self.reports: dict[str, Report] = {}

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    def run(self, call: ToolCall) -> ToolStep:
        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            return self._error(call, "arguments are not valid JSON")
        if not isinstance(args, dict):
            return self._error(call, "arguments must be a JSON object")
        if call.name not in ("check_rule", "report_violation"):
            return self._error(call, f"unknown tool {call.name!r}")
        rule = self._rules.get(str(args.get("rule_id")))
        if rule is None:
            known = ", ".join(self._rules)
            return self._error(call, f"unknown rule_id {args.get('rule_id')!r}; use one of {known}")
        if call.name == "check_rule":
            return self._check(call, rule)
        return self._report(call, rule, args)

    def _check(self, call: ToolCall, rule: Rule) -> ToolStep:
        usage = None
        if rule.id not in self.checks:
            self.checks[rule.id] = check_rule(
                self._vlm, rule, self._frames, self._fps, self._prompt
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
        explanation = args.get("explanation")
        if not isinstance(explanation, str) or not explanation.strip():
            return self._error(call, "explanation is required")
        report = Report(rule.id, _num(args.get("start_s")), _num(args.get("end_s")), explanation)
        self.reports[rule.id] = report
        return ToolStep(call.name, call.arguments, json.dumps({"recorded": rule.id}))

    def _error(self, call: ToolCall, message: str) -> ToolStep:
        return ToolStep(call.name, call.arguments, json.dumps({"error": message}))


def run_agent(
    chat: ChatClient,
    tools: ClipTools,
    rules: list[Rule],
    version: str,
    duration_s: float,
    max_steps: int,
) -> AgentResult:
    messages: list[Message] = [
        {"role": "system", "content": system_prompt(version, rules, tools.frame_count)},
        {"role": "user", "content": f"The clip is {duration_s:.1f} s long. Check it."},
    ]
    specs = tool_specs(rules)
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
    total = Usage(
        sum(u.prompt_tokens for u in usages),
        sum(u.completion_tokens for u in usages),
        sum(u.latency_s for u in usages),
        calls=float(len(usages)),
    )
    out = []
    for rule, share in zip(rules, _split(total, len(rules)), strict=True):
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
