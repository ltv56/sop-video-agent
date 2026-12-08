import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from sop_video_agent.agent import (
    AGENTS,
    Clip,
    ClipTools,
    Step,
    ToolStep,
    agent_results,
    run_agent,
)
from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.check import (
    CheckResult,
    Usage,
    Verdict,
    check_all,
    check_rule,
    clip_frames,
)
from sop_video_agent.eval import Prediction
from sop_video_agent.ingest import probe
from sop_video_agent.recheck import RECHECKS, recheck
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import ChatClient, VLMClient
from sop_video_agent.zones import ZONES, Cameras, Detector, zone_check

PROMPT_VERSION = "v1"
RUN_SCHEMA = 2


def digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class RunConfig:
    model: str
    fps: float
    max_frames: int
    split: str
    prompt_version: str = PROMPT_VERSION
    frame_strategy: str = "even"
    workers: int = 1
    ask: str = "per-rule"
    max_side: int = 640
    per_label: int = 0
    rules: str = ""
    clip_set: str = ""
    seed: int = 0
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    agent: str = "none"
    max_steps: int = 0
    recheck: str = "none"
    zones: str = "none"
    cameras: str = ""
    max_tokens: int = 512
    temperature: float = 0.0

    def digest(self) -> str:
        data = asdict(self)
        for key, default in ADDED_LATER.items():
            if data[key] == default:
                del data[key]
        return digest(data)


# Fields added after runs were published. Left out of the id while unset, so
# rerunning an old setup gives the old id.
ADDED_LATER: dict[str, object] = {
    "agent": "none",
    "max_steps": 0,
    "recheck": "none",
    "zones": "none",
    "cameras": "",
    "max_tokens": 512,
    "temperature": 0.0,
}


@dataclass(frozen=True)
class ClipRun:
    label: ClipLabel
    duration_s: float
    results: list[CheckResult] = field(default_factory=list)
    trace: list[Step] = field(default_factory=list)
    stopped: str = ""
    camera: str = ""


@dataclass(frozen=True)
class RunMeta:
    mode: str = ""
    model_calls: int = 0
    cache_hits: int = 0
    started_at: str = ""
    wall_s: float = 0.0
    code_version: str = ""


@dataclass(frozen=True)
class RunResult:
    run_id: str
    config: RunConfig
    clips: list[ClipRun]
    meta: RunMeta = field(default_factory=RunMeta)


def resolve_config(config: RunConfig, rules: list[Rule], labels: list[ClipLabel]) -> RunConfig:
    return replace(
        config,
        rules=digest([rule.model_dump() for rule in rules]),
        clip_set=digest(sorted(lab.clip_id for lab in labels)),
    )


def run_pipeline(
    labels: list[ClipLabel],
    rules: list[Rule],
    vlm: VLMClient,
    root: Path,
    config: RunConfig,
    on_clip: Callable[[int, int], None] | None = None,
    chat: ChatClient | None = None,
    detector: Detector | None = None,
    cameras: Cameras | None = None,
) -> RunResult:
    config = resolve_config(config, rules, labels)
    if config.agent != "none" and chat is None:
        raise ValueError("an agent run needs a chat model")
    if config.zones != "none":
        if detector is None or cameras is None:
            raise ValueError("a zones run needs a detector and the cameras")
        if cameras.digest != config.cameras:
            raise ValueError("cameras changed since this run was made")
    done = 0

    def one(label: ClipLabel) -> ClipRun:
        nonlocal done
        video = root / label.path
        frames = clip_frames(video, config.fps, config.max_frames)
        duration = probe(video).duration_s
        if chat is not None and config.agent != "none":
            clip = Clip(video, duration, frames, config.fps, config.max_side)
            spec = AGENTS[config.agent]
            tools = ClipTools(vlm, rules, clip, config.prompt_version, spec)
            found = run_agent(chat, tools, config.max_steps)
            run = ClipRun(label, duration, agent_results(found, rules), found.steps, found.stopped)
        else:
            zoned: dict[str, CheckResult] = {}
            camera = cameras.match(frames[0].image) if cameras and config.zones != "none" else None
            if camera is not None and detector is not None:
                zone_spec = ZONES[config.zones]
                for rule in rules:
                    if rule.id in camera.zones:
                        zoned[rule.id] = zone_check(detector, camera, rule.id, frames, zone_spec)
            asked = [rule for rule in rules if rule.id not in zoned]
            if config.ask == "all":
                results = check_all(vlm, asked, frames, config.fps) if asked else []
            else:
                results = [
                    check_rule(vlm, rule, frames, config.fps, config.prompt_version)
                    for rule in asked
                ]
            trace: list[Step] = []
            if config.recheck != "none":
                clip = Clip(video, duration, frames, config.fps, config.max_side)
                results, trace = recheck(vlm, clip, results, RECHECKS[config.recheck])
            by_rule = {res.rule_id: res for res in results} | zoned
            results = [by_rule[rule.id] for rule in rules]
            run = ClipRun(label, duration, results, trace, camera=camera.id if camera else "")
        done += 1
        if on_clip:
            on_clip(done, len(labels))
        return run

    with ThreadPoolExecutor(max(1, config.workers)) as pool:
        clips = list(pool.map(one, labels))
    return RunResult(config.digest(), config, clips)


def verify_run(
    saved: RunResult,
    rules: list[Rule],
    vlm: VLMClient,
    root: Path,
    chat: ChatClient | None = None,
    detector: Detector | None = None,
    cameras: Cameras | None = None,
) -> list[str]:
    """Rerun a saved run on its own clips and list every answer that comes out different."""
    if saved.config.frame_strategy != "even":
        raise ValueError(f"frame strategy {saved.config.frame_strategy!r} is no longer supported")
    labels = [clip.label for clip in saved.clips]
    if (
        saved.config.rules
        and resolve_config(saved.config, rules, labels).rules != saved.config.rules
    ):
        raise ValueError("rules changed since this run was made")
    again = run_pipeline(
        labels, rules, vlm, root, saved.config, chat=chat, detector=detector, cameras=cameras
    )

    def answers(run: RunResult) -> dict[tuple[str, str], tuple[str, Verdict]]:
        return {
            (clip.label.clip_id, res.rule_id): (res.raw, res.verdict)
            for clip in run.clips
            for res in clip.results
        }

    old, new = answers(saved), answers(again)
    problems = []
    for key in sorted(old.keys() | new.keys()):
        if key not in new or key not in old:
            problems.append(f"{key[0]} {key[1]}: only in {'saved' if key in old else 'new'} run")
        elif old[key][0] != new[key][0]:
            problems.append(f"{key[0]} {key[1]}: answer differs")
        elif old[key][1] != new[key][1]:
            problems.append(f"{key[0]} {key[1]}: same answer, verdict parsed differently")
    return problems


def to_predictions(run: RunResult) -> list[Prediction]:
    return [
        Prediction(
            clip_id=clip.label.clip_id,
            rule_id=res.rule_id,
            truth=clip.label.violation and clip.label.rule == res.rule_id,
            flagged=res.verdict.violation,
            clip_has_violation=clip.label.violation,
        )
        for clip in run.clips
        for res in clip.results
    ]


def save_run(run: RunResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"schema": RUN_SCHEMA, **asdict(run)}
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def _step(data: dict[str, Any]) -> Step:
    tools = [
        ToolStep(**{**t, "usage": Usage(**t["usage"]) if t["usage"] else None})
        for t in data["tools"]
    ]
    return Step(data["text"], tools, Usage(**data["usage"]))


def load_run(path: Path) -> RunResult:
    data = json.loads(path.read_text(encoding="utf-8"))
    clips = [
        ClipRun(
            label=ClipLabel(**c["label"]),
            duration_s=c["duration_s"],
            results=[
                CheckResult(
                    rule_id=r["rule_id"],
                    verdict=Verdict(**r["verdict"]),
                    usage=Usage(**r["usage"]),
                    raw=r["raw"],
                )
                for r in c["results"]
            ],
            trace=[_step(s) for s in c.get("trace", [])],
            stopped=c.get("stopped", ""),
            camera=c.get("camera", ""),
        )
        for c in data["clips"]
    ]
    stored = data["config"]
    # Older files have no run_id: it was the digest of the config as saved then.
    run_id = data.get("run_id") or digest(stored)
    config = RunConfig(**{"frame_strategy": "first", **stored})
    return RunResult(run_id, config, clips, RunMeta(**data.get("meta", {})))
