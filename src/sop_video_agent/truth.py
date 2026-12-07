"""Ground truth per video, built from the dataset's per-clip labels.

The dataset files some videos more than once under different clip ids, usually once
per violation class. A copy's label says nothing about the other classes, so the
labels of all copies are joined per video (by file hash). A rule labelled both ways
is a conflict and is not scored. A rule no copy is labelled for counts as no
violation, as with single-label scoring.

Clips cut from the same footage form one recording; copies of one video always do.
Their errors go together, so the bootstrap resamples whole recordings. A recording
with any clip in train belongs to train, so test scores never include footage seen
during tuning.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.eval import Prediction
from sop_video_agent.overlap import recordings
from sop_video_agent.pipeline import RunResult, digest


@dataclass(frozen=True)
class VideoTruth:
    video: str
    clips: list[str]
    split: str
    labels: list[str]
    rules: dict[str, bool]
    conflicts: list[str] = field(default_factory=list)
    recording: str = ""  # first clip id of the footage this video was cut from

    @property
    def clean(self) -> bool:
        return not self.conflicts and not any(self.rules.values())


@dataclass(frozen=True)
class TruthTable:
    videos: list[VideoTruth]

    def by_clip(self) -> dict[str, VideoTruth]:
        return {clip_id: video for video in self.videos for clip_id in video.clips}

    def digest(self) -> str:
        return digest([asdict(video) for video in self.videos])


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def build_truth(
    labels: list[ClipLabel], root: Path, shared: Sequence[tuple[str, str]] = ()
) -> list[VideoTruth]:
    """shared: pairs of clips cut from the same footage (sva overlaps)."""
    groups: dict[str, list[ClipLabel]] = {}
    for lab in sorted(labels, key=lambda x: x.clip_id):
        groups.setdefault(file_hash(root / lab.path), []).append(lab)
    same_file = [(g[0].clip_id, other.clip_id) for g in groups.values() for other in g[1:]]
    recording = {clip: group[0] for group in recordings([*same_file, *shared]) for clip in group}
    in_train = {recording.get(lab.clip_id, lab.clip_id) for lab in labels if lab.split == "train"}
    videos = []
    for video, copies in groups.items():
        seen: dict[str, set[bool]] = {}
        for copy in copies:
            seen.setdefault(copy.rule, set()).add(copy.violation)
        rec = recording.get(copies[0].clip_id, copies[0].clip_id)
        videos.append(
            VideoTruth(
                video=video,
                clips=[c.clip_id for c in copies],
                split="train" if rec in in_train else copies[0].split,
                labels=sorted({c.label for c in copies}),
                rules={r: v.pop() for r, v in sorted(seen.items()) if len(v) == 1},
                conflicts=sorted(r for r, v in seen.items() if len(v) > 1),
                recording=rec,
            )
        )
    return sorted(videos, key=lambda v: v.clips[0])


def save_truth(videos: list[VideoTruth], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(video), sort_keys=True) for video in videos]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_truth(path: Path) -> TruthTable:
    with path.open(encoding="utf-8") as f:
        return TruthTable([VideoTruth(**json.loads(line)) for line in f if line.strip()])


@dataclass(frozen=True)
class Scored:
    predictions: list[Prediction]
    videos: int
    folded: int
    dropped: int
    disagreements: int
    excluded: int


def score_run(run: RunResult, table: TruthTable) -> Scored:
    """Predictions for one copy per video, against the joined labels of that video.

    folded: extra copies of a video already scored. dropped: copies of videos that
    belong to another split. disagreements: folded copies whose verdicts differ from
    the scored copy. excluded: (video, rule) pairs skipped for conflicting labels.
    """
    by_clip = table.by_clip()
    missing = [c.label.clip_id for c in run.clips if c.label.clip_id not in by_clip]
    if missing:
        raise ValueError(f"clips missing from the label table: {', '.join(missing)}")
    kept: dict[str, list[bool]] = {}
    predictions: list[Prediction] = []
    folded = dropped = disagreements = excluded = 0
    for clip in run.clips:
        video = by_clip[clip.label.clip_id]
        flags = [r.verdict.violation for r in clip.results]
        if video.split != run.config.split:
            dropped += 1
            continue
        if video.video in kept:
            folded += 1
            disagreements += kept[video.video] != flags
            continue
        kept[video.video] = flags
        for res in clip.results:
            if res.rule_id in video.conflicts:
                excluded += 1
                continue
            predictions.append(
                Prediction(
                    clip_id=clip.label.clip_id,
                    rule_id=res.rule_id,
                    truth=video.rules.get(res.rule_id, False),
                    flagged=res.verdict.violation,
                    clip_has_violation=not video.clean,
                    group=video.recording,
                )
            )
    return Scored(predictions, len(kept), folded, dropped, disagreements, excluded)
