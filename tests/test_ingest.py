from pathlib import Path

from sop_video_agent.ingest import probe, sample_frames


def test_probe(sample_video: Path) -> None:
    info = probe(sample_video)
    assert info.width == 64
    assert info.height == 48
    assert info.fps == 10
    assert abs(info.duration_s - 5.0) < 0.2


def test_sample_frames_at_1fps(sample_video: Path) -> None:
    frames = sample_frames(sample_video, fps=1.0)
    assert [round(f.t) for f in frames] == [0, 1, 2, 3, 4]
    assert frames[0].image.shape == (48, 64, 3)


def test_sample_frames_range(sample_video: Path) -> None:
    frames = sample_frames(sample_video, fps=2.0, start_s=1.0, end_s=3.0)
    assert [f.t for f in frames] == [1.0, 1.5, 2.0, 2.5]


def test_pick_evenly_spans_the_whole_clip() -> None:
    from sop_video_agent.ingest import pick_evenly

    items = list(range(20))
    assert pick_evenly(items, 4) == [0, 5, 10, 15]
    assert pick_evenly(items, 50) == items
    assert pick_evenly([], 3) == []
