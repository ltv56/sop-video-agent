"""Read-only API behind the dashboard: the runs listed in results/benchmark.yaml."""

import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from fastapi import APIRouter, HTTPException, Response
from PIL import Image
from pydantic import BaseModel

from sop_video_agent.eval import false_alarm_rate, rule_metrics
from sop_video_agent.ingest import sample_frames
from sop_video_agent.pipeline import ClipRun, RunResult, load_run
from sop_video_agent.report import changed_settings, compare_metrics, score, summarize_usage
from sop_video_agent.results import SPLIT_ROLE, load_benchmark, method
from sop_video_agent.truth import TruthTable, load_truth


class RuleF1(BaseModel):
    rule: str
    f1: float


class RunSummary(BaseModel):
    run_id: str
    method: str
    model: str
    prompt_version: str
    max_side: int
    split: str
    units: int
    unit: str
    f1: list[RuleF1]
    mean_f1: float
    false_alarms: float
    latency_p50_s: float
    workers: int


class MetricDiff(BaseModel):
    name: str
    a: float
    b: float
    diff: float
    lo: float
    hi: float
    change: Literal["better", "worse", "no clear difference"]
    higher_is_better: bool


class Comparison(BaseModel):
    a: str
    b: str
    units: int
    unit: str
    resampled: str
    resampled_units: int
    boot_n: int
    seed: int
    changed: list[str]
    metrics: list[MetricDiff]


class Verdict(BaseModel):
    clip_id: str
    label: str
    duration_s: float
    rule: str
    truth: bool
    a: bool
    b: bool
    status: Literal["fixed", "broke"]


class Answer(BaseModel):
    violation: bool
    start_s: float | None
    end_s: float | None
    explanation: str
    latency_s: float
    calls: float


class RuleAnswers(BaseModel):
    rule: str
    truth: bool | None  # None when the labels do not score this clip on its own
    a: Answer
    b: Answer


class ClipDetail(BaseModel):
    clip_id: str
    label: str
    duration_s: float
    camera: str
    rules: list[RuleAnswers]


class Person(BaseModel):
    rule: str
    t: float
    x: float
    y: float
    score: float
    inside: bool


class Zones(BaseModel):
    run_id: str
    camera: str
    zones: dict[str, list[list[float]]]
    people: list[Person]


BOOT_N = 1000


class Board:
    """Runs and labels, read once from a results folder."""

    def __init__(self, results: Path, data: Path, cameras: Path) -> None:
        self.configure(results, data, cameras)

    def configure(self, results: Path, data: Path, cameras: Path | None = None) -> None:
        self.results = results
        self.data = data
        self.cameras = cameras or results / "cameras.yaml"
        self._runs: dict[str, RunResult] | None = None
        self._truth: TruthTable | None = None
        self._compared: dict[tuple[str, str], Comparison] = {}

    def run(self, run_id: str) -> RunResult:
        run = self.runs().get(run_id)
        if run is None:
            raise HTTPException(404, f"no published run {run_id}")
        return run

    def compare(self, a: str, b: str) -> Comparison:
        # about 6 s per pair on the real runs, so keep each answer
        if (a, b) not in self._compared:
            self._compared[a, b] = compare(self.run(a), self.run(b), self.truth())
        return self._compared[a, b]

    def runs(self) -> dict[str, RunResult]:
        if self._runs is None:
            path = self.results / "benchmark.yaml"
            if not path.exists():
                self._runs = {}
                return self._runs
            bench = load_benchmark(path)
            runs = {rid: load_run(self.results / f"{rid}.json") for rid in bench.runs}
            # set both only once everything loaded, so one failure cannot leave runs without labels
            self._truth = load_truth(self.results / bench.labels) if bench.labels else None
            self._runs = runs
        return self._runs

    def truth(self) -> TruthTable | None:
        self.runs()
        return self._truth


def summarize(run: RunResult, truth: TruthTable | None) -> RunSummary:
    cfg = run.config
    scoring = score(run, truth)
    preds = scoring.predictions
    f1 = [RuleF1(rule=r, f1=rule_metrics(preds, r).f1) for r in sorted({p.rule_id for p in preds})]
    return RunSummary(
        run_id=run.run_id,
        method=method(cfg).replace("`", ""),
        model=cfg.model,
        prompt_version=cfg.prompt_version,
        max_side=cfg.max_side,
        split=SPLIT_ROLE.get(cfg.split, cfg.split),
        units=scoring.count,
        unit=scoring.unit,
        f1=f1,
        mean_f1=sum(r.f1 for r in f1) / len(f1) if f1 else 0.0,
        false_alarms=false_alarm_rate(preds),
        latency_p50_s=summarize_usage(run).p50_s,
        workers=cfg.workers,
    )


def compare(a: RunResult, b: RunResult, truth: TruthTable | None) -> Comparison:
    scoring = score(a, truth)
    try:
        metrics = compare_metrics(a, b, BOOT_N, truth)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    return Comparison(
        a=a.run_id,
        b=b.run_id,
        units=scoring.count,
        unit=scoring.unit,
        resampled=scoring.resampled,
        resampled_units=len({p.group or p.clip_id for p in scoring.predictions}),
        boot_n=BOOT_N,
        seed=a.config.seed,
        changed=changed_settings(a, b),
        metrics=[
            MetricDiff(
                name=m.name,
                a=m.a,
                b=m.b,
                diff=m.diff,
                lo=m.lo,
                hi=m.hi,
                change=m.change,  # type: ignore[arg-type]
                higher_is_better=m.higher_is_better,
            )
            for m in metrics
        ],
    )


def changed_verdicts(a: RunResult, b: RunResult, truth: TruthTable | None) -> list[Verdict]:
    """Clip-rule pairs that one run gets right and the other wrong, broken ones first."""
    clips = {c.label.clip_id: c for c in a.clips}
    pb = {(p.clip_id, p.rule_id): p for p in score(b, truth).predictions}
    out = []
    for p in score(a, truth).predictions:
        q = pb.get((p.clip_id, p.rule_id))
        if q is None or (p.flagged == p.truth) == (q.flagged == q.truth):
            continue
        out.append(
            Verdict(
                clip_id=p.clip_id,
                label=clips[p.clip_id].label.label if p.clip_id in clips else "",
                duration_s=clips[p.clip_id].duration_s if p.clip_id in clips else 0.0,
                rule=p.rule_id,
                truth=p.truth,
                a=p.flagged,
                b=q.flagged,
                status="fixed" if q.flagged == q.truth else "broke",
            )
        )
    return sorted(out, key=lambda v: (v.status != "broke", v.rule, v.clip_id))


def find_clip(run: RunResult, clip_id: str) -> ClipRun:
    for clip in run.clips:
        if clip.label.clip_id == clip_id:
            return clip
    raise HTTPException(404, f"run {run.run_id} has no clip {clip_id}")


def answers(clip: ClipRun) -> dict[str, Answer]:
    return {
        r.rule_id: Answer(
            violation=r.verdict.violation,
            start_s=r.verdict.start_s,
            end_s=r.verdict.end_s,
            explanation=r.verdict.explanation,
            latency_s=r.usage.latency_s,
            calls=r.usage.calls,
        )
        for r in clip.results
    }


def clip_detail(a: RunResult, b: RunResult, clip_id: str, truth: TruthTable | None) -> ClipDetail:
    ca, cb = find_clip(a, clip_id), find_clip(b, clip_id)
    said = {p.rule_id: p.truth for p in score(a, truth).predictions if p.clip_id == clip_id}
    aa, ab = answers(ca), answers(cb)
    return ClipDetail(
        clip_id=clip_id,
        label=ca.label.label,
        duration_s=ca.duration_s,
        camera=ca.camera,
        rules=[
            RuleAnswers(rule=r, truth=said.get(r), a=aa[r], b=ab[r])
            for r in sorted(aa.keys() & ab.keys())
        ],
    )


MAX_WIDTH = 1920


# clips have one keyframe, so each frame decodes from the start (~0.5-1 s); keep the answers
@lru_cache(maxsize=512)
def frame_jpeg(video: Path, t: float, width: int) -> bytes:
    frames = sample_frames(video, fps=1.0, start_s=max(0.0, t), end_s=max(0.0, t) + 1.0)
    if not frames:
        raise HTTPException(404, f"no frame at {t} s")
    image = frames[0].image
    img = Image.fromarray(image)
    width = max(16, min(width, MAX_WIDTH, img.width))
    img = img.resize((width, round(width * img.height / img.width)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return buf.getvalue()


def clip_zones(runs: dict[str, RunResult], clip_id: str, cameras: Path) -> Zones:
    """Feet a zones run found in this clip (the latest published run that has it)."""
    for run in reversed(list(runs.values())):
        if run.config.zones in ("", "none"):
            continue
        clip = next((c for c in run.clips if c.label.clip_id == clip_id), None)
        if clip is None or not clip.camera:
            continue
        people = []
        for r in clip.results:
            found = json.loads(r.raw).get("people") if r.raw.startswith("{") else None
            for t, x, y, conf, inside in found or []:
                people.append(Person(rule=r.rule_id, t=t, x=x, y=y, score=conf, inside=inside))
        polygons: dict[str, list[list[float]]] = {}
        if cameras.exists():
            for cam in yaml.safe_load(cameras.read_text(encoding="utf-8"))["cameras"]:
                if cam["id"] == clip.camera:
                    polygons = cam.get("zones", {})
        return Zones(run_id=run.run_id, camera=clip.camera, zones=polygons, people=people)
    return Zones(run_id="", camera="", zones={}, people=[])


board = Board(Path("results"), Path("data/behaviours"), Path("config/cameras.yaml"))
router = APIRouter(prefix="/api")


@router.get("/runs")
def list_runs() -> list[RunSummary]:
    truth = board.truth()
    return [summarize(run, truth) for run in board.runs().values()]


@router.get("/compare")
def compare_runs(a: str, b: str) -> Comparison:
    return board.compare(a, b)


@router.get("/verdicts")
def list_verdicts(a: str, b: str) -> list[Verdict]:
    return changed_verdicts(board.run(a), board.run(b), board.truth())


@router.get("/frame", response_class=Response, responses={200: {"content": {"image/jpeg": {}}}})
def get_frame(clip: str, t: float, w: int = 640) -> Response:
    """One frame of a clip, read from the local dataset (it is not in the repo)."""
    path = next(
        (
            c.label.path
            for run in board.runs().values()
            for c in run.clips
            if c.label.clip_id == clip
        ),
        None,
    )
    if path is None:
        raise HTTPException(404, f"no published run has clip {clip}")
    video = board.data / path
    if not video.exists():
        raise HTTPException(404, f"frames need the local dataset; {video} is missing")
    jpeg = frame_jpeg(video, t, w)
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@router.get("/clip")
def get_clip(a: str, b: str, clip: str) -> ClipDetail:
    return clip_detail(board.run(a), board.run(b), clip, board.truth())


@router.get("/zones")
def get_zones(clip: str) -> Zones:
    return clip_zones(board.runs(), clip, board.cameras)
