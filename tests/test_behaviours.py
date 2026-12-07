from pathlib import Path

from sop_video_agent.behaviours import ClipLabel, label_from_sample


def test_unsafe_label_maps_to_rule() -> None:
    sample = {
        "filepath": "data/3_te5.mp4",
        "tags": ["test"],
        "ground_truth": {"label": "Carrying Overload with Forklift"},
    }
    assert label_from_sample(sample) == ClipLabel(
        clip_id="3_te5",
        path="data/3_te5.mp4",
        split="test",
        label="Carrying Overload with Forklift",
        rule="R4",
        violation=True,
    )


def test_safe_label_is_not_violation() -> None:
    sample = {
        "filepath": "data/6_tr1.mp4",
        "tags": ["train"],
        "ground_truth": {"label": "Closed Panel Cover"},
    }
    label = label_from_sample(sample)
    assert label.rule == "R3"
    assert not label.violation
    assert label.split == "train"


def _label(i: int, name: str, split: str = "train") -> ClipLabel:
    return ClipLabel(f"{name}{i}", f"{name}{i}.mp4", split, name, "R1", True)


def test_stratified_sample_caps_each_label_and_is_deterministic() -> None:
    from sop_video_agent.behaviours import stratified_sample

    labels = [_label(i, "a") for i in range(10)] + [_label(i, "b") for i in range(3)]
    first = stratified_sample(labels, per_label=4, seed=0)
    assert first == stratified_sample(labels, per_label=4, seed=0)
    assert sum(lab.label == "a" for lab in first) == 4
    assert sum(lab.label == "b" for lab in first) == 3
    assert first != stratified_sample(labels, per_label=4, seed=1)


def test_manifest_merge_keeps_other_splits(tmp_path: Path) -> None:
    from sop_video_agent.behaviours import merge_manifest, read_manifest

    path = tmp_path / "manifest.jsonl"
    merge_manifest([_label(1, "a", "test")], path)
    merge_manifest([_label(2, "a", "train"), _label(1, "a", "test")], path)
    assert sorted(lab.clip_id for lab in read_manifest(path)) == ["a1", "a2"]
