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
