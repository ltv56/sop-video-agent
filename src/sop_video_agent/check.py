import json
import re
from dataclasses import dataclass
from pathlib import Path

from sop_video_agent.ingest import pick_evenly, sample_frames
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import VLMClient

PROMPT_V1 = """You are reviewing frames from a factory camera clip, \
sampled in time order at {fps} fps.
Rule: {title}
Question: {question}
Answer with a single JSON object and nothing else:
{{"violation": true or false, "start_s": seconds or null, "end_s": seconds or null, \
"explanation": "one sentence describing what is visible"}}"""

PROMPT_V2 = "\n".join(
    [
        "You are a careful safety inspector reviewing frames from a factory camera clip, "
        "sampled in time order at {fps} fps.",
        "Rule: {title}",
        "Question: {question}",
        "Most clips are normal. Answer true only if the violation is clearly visible in at "
        "least two frames. If you are unsure, or the scene is ambiguous, answer false.",
        "First describe what is visible, then decide. "
        "Answer with a single JSON object and nothing else:",
        '{{"explanation": "one or two sentences on what is visible", '
        '"violation": true or false, "start_s": seconds or null, "end_s": seconds or null}}',
    ]
)

PROMPT_ALL = "\n".join(
    [
        "You are a careful safety inspector reviewing frames from a factory camera clip, "
        "sampled in time order at {fps} fps.",
        "Check each rule below independently. Most clips are normal. Answer true only if the "
        "violation is clearly visible in at least two frames. If you are unsure, answer false.",
        "{rules}",
        "Answer with a single JSON object and nothing else, with one entry per rule id:",
        '{{"<rule id>": {{"explanation": "one sentence on what is visible", '
        '"violation": true or false, "start_s": seconds or null, "end_s": seconds or null}}}}',
    ]
)

PROMPT_V3 = "\n".join(
    [
        "You are a careful safety inspector reviewing frames from a factory camera clip, "
        "sampled in time order at {fps} fps.",
        "Rule: {title}",
        "Question: {question}",
        "{hint}",
        "Most clips are normal. Answer true only if the violation is clearly visible in at "
        "least two frames. If you are unsure, or the scene is ambiguous, answer false.",
        "First describe what is visible, then decide. "
        "Answer with a single JSON object and nothing else:",
        '{{"explanation": "one or two sentences on what is visible", '
        '"violation": true or false, "start_s": seconds or null, "end_s": seconds or null}}',
    ]
)

PROMPTS = {"v1": PROMPT_V1, "v2": PROMPT_V2, "v3": PROMPT_V3}


def render_prompt(version: str, rule: Rule, fps: float) -> str:
    hint = f"Hint: {rule.hint}" if rule.hint else ""
    text = PROMPTS[version].format(fps=fps, title=rule.title, question=rule.question, hint=hint)
    return "\n".join(line for line in text.split("\n") if line != "") if version == "v3" else text


@dataclass(frozen=True)
class Verdict:
    violation: bool
    start_s: float | None
    end_s: float | None
    explanation: str
    parse_error: bool


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    calls: float = 1.0


@dataclass(frozen=True)
class CheckResult:
    rule_id: str
    verdict: Verdict
    usage: Usage
    raw: str


def parse_verdict(text: str) -> Verdict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for match in re.finditer(r"\{.*?\}", text, flags=re.DOTALL):
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("violation"), bool):
            return Verdict(
                violation=data["violation"],
                start_s=_num(data.get("start_s")),
                end_s=_num(data.get("end_s")),
                explanation=str(data.get("explanation", "")),
                parse_error=False,
            )
    return Verdict(False, None, None, "", parse_error=True)


def _num(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def check_rule(
    vlm: VLMClient,
    rule: Rule,
    video: Path,
    fps: float,
    max_frames: int,
    prompt_version: str = "v1",
) -> CheckResult:
    frames = pick_evenly(sample_frames(video, fps=fps), max_frames)
    prompt = render_prompt(prompt_version, rule, fps)
    res = vlm.ask([f.image for f in frames], prompt)
    return CheckResult(
        rule_id=rule.id,
        verdict=parse_verdict(res.text),
        usage=Usage(res.prompt_tokens, res.completion_tokens, res.latency_s),
        raw=res.text,
    )


def parse_multi(text: str, rule_ids: list[str]) -> dict[str, Verdict]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    data: object = None
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            data = None
    out: dict[str, Verdict] = {}
    for rid in rule_ids:
        entry = data.get(rid) if isinstance(data, dict) else None
        if isinstance(entry, dict) and isinstance(entry.get("violation"), bool):
            out[rid] = Verdict(
                violation=entry["violation"],
                start_s=_num(entry.get("start_s")),
                end_s=_num(entry.get("end_s")),
                explanation=str(entry.get("explanation", "")),
                parse_error=False,
            )
        else:
            out[rid] = Verdict(False, None, None, "", parse_error=True)
    return out


def check_all(
    vlm: VLMClient, rules: list[Rule], video: Path, fps: float, max_frames: int
) -> list[CheckResult]:
    frames = pick_evenly(sample_frames(video, fps=fps), max_frames)
    listing = "\n".join(
        f"- {r.id} ({r.title}): {r.question}" + (f" Hint: {r.hint}" if r.hint else "")
        for r in rules
    )
    prompt = PROMPT_ALL.format(fps=fps, rules=listing)
    res = vlm.ask([f.image for f in frames], prompt)
    verdicts = parse_multi(res.text, [r.id for r in rules])
    n = len(rules)
    usage = Usage(
        res.prompt_tokens // n, res.completion_tokens // n, res.latency_s / n, calls=1 / n
    )
    return [CheckResult(r.id, verdicts[r.id], usage, res.text) for r in rules]
