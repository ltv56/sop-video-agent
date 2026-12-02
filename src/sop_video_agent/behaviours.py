import json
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


def write_manifest(labels: list[ClipLabel], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for label in labels:
            f.write(json.dumps(asdict(label)) + "\n")


def read_manifest(path: Path) -> list[ClipLabel]:
    with path.open(encoding="utf-8") as f:
        return [ClipLabel(**json.loads(line)) for line in f if line.strip()]


def fetch(root: Path, split: str) -> list[ClipLabel]:
    from huggingface_hub import hf_hub_download

    samples_file = hf_hub_download(REPO_ID, "samples.json", repo_type="dataset", local_dir=root)
    with open(samples_file, encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    labels = [label_from_sample(s) for s in samples]
    selected = [lab for lab in labels if split in ("all", lab.split)]
    for lab in selected:
        hf_hub_download(REPO_ID, lab.path, repo_type="dataset", local_dir=root)
    write_manifest(selected, root / "manifest.jsonl")
    return selected
