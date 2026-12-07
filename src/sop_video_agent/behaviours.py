import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ID = "yangyayaa/Safe_and_Unsafe_Behaviours"

RULE_BY_LABEL: dict[str, tuple[str, bool]] = {
    "Safe Walkway Violation": ("R1", True),
    "Safe Walkway": ("R1", False),
    "Unauthorized Intervention": ("R2", True),
    "Authorized Intervention": ("R2", False),
    "Opened Panel Cover": ("R3", True),
    "Closed Panel Cover": ("R3", False),
    "Carrying Overload with Forklift": ("R4", True),
    "Safe Carrying": ("R4", False),
}


@dataclass(frozen=True)
class ClipLabel:
    clip_id: str
    path: str
    split: str
    label: str
    rule: str
    violation: bool


def label_from_sample(sample: dict[str, Any]) -> ClipLabel:
    path: str = sample["filepath"]
    label: str = sample["ground_truth"]["label"]
    rule, violation = RULE_BY_LABEL[label]
    return ClipLabel(
        clip_id=Path(path).stem,
        path=path,
        split=sample["tags"][0],
        label=label,
        rule=rule,
        violation=violation,
    )


def read_samples(path: Path) -> list[ClipLabel]:
    with path.open(encoding="utf-8") as f:
        return [label_from_sample(s) for s in json.load(f)["samples"]]


def write_manifest(labels: list[ClipLabel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for label in labels:
            f.write(json.dumps(asdict(label)) + "\n")


def read_manifest(path: Path) -> list[ClipLabel]:
    with path.open(encoding="utf-8") as f:
        return [ClipLabel(**json.loads(line)) for line in f if line.strip()]


def stratified_sample(labels: list[ClipLabel], per_label: int, seed: int) -> list[ClipLabel]:
    rng = random.Random(seed)
    by_label: dict[str, list[ClipLabel]] = {}
    for lab in sorted(labels, key=lambda x: x.clip_id):
        by_label.setdefault(lab.label, []).append(lab)
    picked: list[ClipLabel] = []
    for group in by_label.values():
        picked += rng.sample(group, min(per_label, len(group)))
    return picked


def merge_manifest(labels: list[ClipLabel], path: Path) -> None:
    existing = {lab.clip_id: lab for lab in read_manifest(path)} if path.exists() else {}
    existing.update({lab.clip_id: lab for lab in labels})
    write_manifest(sorted(existing.values(), key=lambda x: x.clip_id), path)


def fetch(root: Path, split: str, per_label: int = 0, seed: int = 0) -> list[ClipLabel]:
    from huggingface_hub import hf_hub_download

    samples_file = hf_hub_download(REPO_ID, "samples.json", repo_type="dataset", local_dir=root)
    labels = read_samples(Path(samples_file))
    selected = [lab for lab in labels if split in ("all", lab.split)]
    if per_label:
        selected = stratified_sample(selected, per_label, seed)
    for lab in selected:
        hf_hub_download(REPO_ID, lab.path, repo_type="dataset", local_dir=root)
    merge_manifest(selected, root / "manifest.jsonl")
    return selected
