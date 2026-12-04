import hashlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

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
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import VLMClient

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

    def digest(self) -> str:
        return digest(asdict(self))


@dataclass(frozen=True)
class ClipRun:
    label: ClipLabel
    duration_s: float
    results: list[CheckResult] = field(default_factory=list)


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
) -> RunResult:
    config = resolve_config(config, rules, labels)
    done = 0

    def one(label: ClipLabel) -> ClipRun:
        nonlocal done
        video = root / label.path
        frames = clip_frames(video, config.fps, config.max_frames)
        if config.ask == "all":
            results = check_all(vlm, rules, frames, config.fps)
        else:
            results = [
                check_rule(vlm, rule, frames, config.fps, config.prompt_version) for rule in rules
            ]
        run = ClipRun(label, probe(video).duration_s, results)
        done += 1
        if on_clip:
            on_clip(done, len(labels))
        return run

    with ThreadPoolExecutor(max(1, config.workers)) as pool:
        clips = list(pool.map(one, labels))
    return RunResult(config.digest(), config, clips)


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
        )
        for c in data["clips"]
    ]
    stored = data["config"]
    # Older files have no run_id: it was the digest of the config as saved then.
    run_id = data.get("run_id") or digest(stored)
    config = RunConfig(**{"frame_strategy": "first", **stored})
    return RunResult(run_id, config, clips, RunMeta(**data.get("meta", {})))
