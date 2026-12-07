import json
from pathlib import Path

import av
import numpy as np
import pytest

from sop_video_agent import cli
from sop_video_agent.overlap import (
    Match,
    find_overlaps,
    load_pairs,
    match,
    recordings,
    signature,
    write_overlaps,
)

RNG = np.random.default_rng(0)
BACKGROUND = RNG.uniform(60, 200, (36, 64)).astype(np.float32)


def moving(n: int) -> np.ndarray:
    """A bright square crossing a fixed background, one step per frame."""
    frames = np.repeat(BACKGROUND[None], n, axis=0)
    for t in range(n):
        frames[t, 10:20, 2 * t : 2 * t + 8] = 255
    return frames


def noisy(frames: np.ndarray) -> np.ndarray:
    return frames + RNG.normal(0, 0.3, frames.shape).astype(np.float32)


def test_a_trimmed_copy_matches_at_its_offset() -> None:
    a = moving(28)
    found = match("a", a, "b", noisy(a[6:20]))
    assert found is not None
    assert (found.offset, found.overlap) == (6, 14)
    assert found.diff < 0.5
    assert found.same_footage


def test_two_still_views_of_one_camera_are_not_the_same_footage() -> None:
    a = noisy(np.repeat(BACKGROUND[None], 12, axis=0))
    b = noisy(np.repeat(BACKGROUND[None], 12, axis=0))
    found = match("a", a, "b", b)
    assert found is not None and found.diff < 1.0
    assert not found.same_footage


def test_clips_too_short_to_overlap_are_not_compared() -> None:
    assert match("a", moving(3), "b", moving(3)) is None


def test_find_overlaps_skips_other_cameras() -> None:
    a = moving(20)
    other = np.repeat(np.flip(BACKGROUND)[None], 20, axis=0)
    sigs = {"a": a, "b": noisy(a[4:16]), "c": other}
    found = find_overlaps(sigs)
    assert [(m.a, m.b, m.offset) for m in found] == [("a", "b", 4)]


def test_recordings_join_chains_of_pairs() -> None:
    groups = recordings([("a", "b"), ("c", "b"), ("d", "e")])
    assert groups == [["a", "b", "c"], ["d", "e"]]


def test_written_pairs_read_back(tmp_path: Path) -> None:
    path = tmp_path / "overlaps.jsonl"
    write_overlaps([Match("a", "b", 2, 10, 0.4, 3.0)], path)
    assert load_pairs(path) == [("a", "b")]


def write_scene(path: Path, first: int, count: int) -> None:
    """Frames first..first+count of one recording at 10 fps: fixed backdrop, a block moving."""
    backdrop = np.kron(BACKGROUND[:24, :32], np.ones((2, 2))).astype(np.uint8)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for t in range(first, first + count):
            img = np.repeat(backdrop[:, :, None], 3, axis=2)
            img[16:32, t : t + 8] = 255
            out.mux(stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")))
        out.mux(stream.encode(None))


def test_signature_takes_two_grey_frames_a_second(sample_video: Path) -> None:
    sig = signature(sample_video)
    assert sig.shape == (10, 36, 64)
    assert np.all(np.diff(sig.mean(axis=(1, 2))) > 0)


def test_overlaps_command_writes_pairs_and_keeps_signatures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from sop_video_agent.behaviours import ClipLabel, write_manifest

    (tmp_path / "data").mkdir()
    write_scene(tmp_path / "data" / "long.mp4", 0, 56)
    write_scene(tmp_path / "data" / "cut.mp4", 20, 30)
    clips = [
        ClipLabel("0_tr1", "data/long.mp4", "train", "Safe Walkway", "R1", False),
        ClipLabel("0_te1", "data/cut.mp4", "test", "Safe Walkway", "R1", False),
    ]
    write_manifest(clips, tmp_path / "manifest.jsonl")
    out = tmp_path / "overlaps.jsonl"
    cli.main(["--root", str(tmp_path), "overlaps", "--out", str(out)])

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["a"], r["b"], r["offset_s"]) for r in rows] == [("0_te1", "0_tr1", -2.0)]
    assert "1 of 1 test clips share footage with a train clip" in capsys.readouterr().out
    assert (tmp_path / "signatures.npz").exists()
