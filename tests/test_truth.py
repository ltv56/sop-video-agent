from pathlib import Path

import pytest

from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.check import CheckResult, Usage, Verdict
from sop_video_agent.pipeline import ClipRun, RunConfig, RunResult
from sop_video_agent.truth import TruthTable, build_truth, load_truth, save_truth, score_run

LABELS = [
    ClipLabel("a1", "a1.mp4", "train", "Safe Walkway Violation", "R1", True),
    ClipLabel("b1", "b1.mp4", "test", "Unauthorized Intervention", "R2", True),
    ClipLabel("c1", "c1.mp4", "test", "Safe Walkway Violation", "R1", True),
    ClipLabel("d1", "d1.mp4", "test", "Safe Walkway", "R1", False),
    ClipLabel("e1", "e1.mp4", "train", "Safe Carrying", "R4", False),
]
CONTENT = {"a1": b"x", "b1": b"x", "c1": b"y", "d1": b"y", "e1": b"z"}


@pytest.fixture
def table(tmp_path: Path) -> TruthTable:
    for clip_id, data in CONTENT.items():
        (tmp_path / f"{clip_id}.mp4").write_bytes(data)
    return TruthTable(build_truth(LABELS, tmp_path))


def test_copies_of_one_video_share_their_labels(table: TruthTable) -> None:
    by_clip = table.by_clip()
    walkway = by_clip["a1"]
    assert walkway is by_clip["b1"]
    assert walkway.clips == ["a1", "b1"]
    assert walkway.rules == {"R1": True, "R2": True}
    assert walkway.split == "train"
    assert walkway.labels == ["Safe Walkway Violation", "Unauthorized Intervention"]


def test_opposite_labels_for_one_rule_are_a_conflict(table: TruthTable) -> None:
    video = table.by_clip()["c1"]
    assert video.rules == {}
    assert video.conflicts == ["R1"]
    assert video.split == "test"
    assert len(table.videos) == 3


def test_label_table_round_trips(table: TruthTable, tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    save_truth(table.videos, path)
    loaded = load_truth(path)
    assert loaded.videos == table.videos
    assert loaded.digest() == table.digest()


def test_each_video_is_its_own_recording_without_shared_footage(table: TruthTable) -> None:
    assert [v.recording for v in table.videos] == ["a1", "c1", "e1"]


def test_clips_sharing_footage_join_one_recording(tmp_path: Path) -> None:
    for clip_id, data in CONTENT.items():
        (tmp_path / f"{clip_id}.mp4").write_bytes(data)
    by_clip = TruthTable(build_truth(LABELS, tmp_path, shared=[("e1", "d1")])).by_clip()
    assert by_clip["e1"].recording == by_clip["c1"].recording == "c1"
    assert by_clip["a1"].recording == "a1"


def test_test_videos_sharing_footage_with_train_belong_to_train(tmp_path: Path) -> None:
    for clip_id, data in CONTENT.items():
        (tmp_path / f"{clip_id}.mp4").write_bytes(data)
    table = TruthTable(build_truth(LABELS, tmp_path, shared=[("e1", "d1")]))
    assert table.by_clip()["c1"].split == "train"
    scored = score_run(run_over("test", {"c1": True, "d1": True}), table)
    assert (scored.videos, scored.dropped) == (0, 2)


def result(rule_id: str, flagged: bool) -> CheckResult:
    return CheckResult(rule_id, Verdict(flagged, None, None, "", False), Usage(1, 1, 1.0), "raw")


def run_over(split: str, flags: dict[str, bool]) -> RunResult:
    by_id = {lab.clip_id: lab for lab in LABELS}
    clips = [
        ClipRun(by_id[clip_id], 5.0, [result("R1", flag), result("R2", flag)])
        for clip_id, flag in flags.items()
    ]
    return RunResult("r", RunConfig(model="m", fps=1.0, max_frames=8, split=split), clips)


def test_scoring_a_dev_run_folds_copies_and_drops_other_splits(table: TruthTable) -> None:
    scored = score_run(run_over("train", {"a1": True, "b1": False, "c1": True, "e1": False}), table)
    assert (scored.videos, scored.folded, scored.dropped, scored.disagreements) == (2, 1, 1, 1)
    by = {(p.clip_id, p.rule_id): p for p in scored.predictions}
    assert by[("a1", "R2")].truth and by[("a1", "R2")].flagged
    assert not by[("e1", "R1")].truth and not by[("e1", "R1")].clip_has_violation
    assert {p.group for p in scored.predictions} == {"a1", "e1"}


def test_scoring_skips_conflicting_rules_and_leaked_test_copies(table: TruthTable) -> None:
    scored = score_run(run_over("test", {"b1": True, "c1": True, "d1": True}), table)
    assert (scored.videos, scored.folded, scored.dropped, scored.excluded) == (1, 1, 1, 1)
    assert [(p.clip_id, p.rule_id) for p in scored.predictions] == [("c1", "R2")]


def test_scoring_needs_every_clip_in_the_table(table: TruthTable) -> None:
    run = run_over("train", {"a1": True})
    stray = ClipLabel("zz", "zz.mp4", "train", "Safe Carrying", "R4", False)
    run.clips.append(ClipRun(stray, 5.0, []))
    with pytest.raises(ValueError, match="zz"):
        score_run(run, table)


def test_report_scores_against_the_label_table(table: TruthTable) -> None:
    from sop_video_agent.report import render_report

    run = run_over("train", {"a1": True, "b1": True, "e1": False})
    single = render_report(run, boot_n=20)
    assert "labels: one per clip" in single
    assert "| R2 | 1 | 1 | 0 |" in single

    joined = render_report(run, boot_n=20, truth=table)
    assert f"labels: per video, table `{table.digest()}`: 2 videos scored" in joined
    assert "copies folded 1" in joined
    assert "CIs resample 2 recordings" in joined
    assert "| R2 | 1 | 0 | 0 |" in joined


def test_comparison_uses_the_label_table(table: TruthTable) -> None:
    from sop_video_agent.report import compare_metrics

    a = run_over("train", {"a1": False, "b1": False, "e1": False})
    b = run_over("train", {"a1": True, "b1": True, "e1": False})
    r2_recall = {m.name: m for m in compare_metrics(a, b, boot_n=20, truth=table)}["R2 recall"]
    assert (r2_recall.a, r2_recall.b) == (0.0, 1.0)
