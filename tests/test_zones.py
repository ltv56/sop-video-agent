import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.cache import ReplayMiss, VLMCache
from sop_video_agent.ingest import Frame
from sop_video_agent.pipeline import RunConfig, load_run, run_pipeline, save_run
from sop_video_agent.report import render_report
from sop_video_agent.results import method
from sop_video_agent.rules import Rule, load_rules
from sop_video_agent.vlm import VLMResponse
from sop_video_agent.zones import (
    SIZE,
    CachedDetector,
    Camera,
    Cameras,
    Detections,
    ZoneSpec,
    inside,
    load_cameras,
    zone_check,
)

CONFIG = Path(__file__).parent.parent / "config"
TRIANGLE = [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0)]


class ScriptedDetector:
    model = "fake-detector"
    params: dict[str, object] = {"floor": 0.3}

    def __init__(self, boxes: list[list[list[float]]]) -> None:
        self.boxes = boxes
        self.shapes: list[tuple[int, ...]] = []

    def detect(self, image: npt.NDArray[np.uint8]) -> Detections:
        self.shapes.append(image.shape)
        return Detections(self.boxes[(len(self.shapes) - 1) % len(self.boxes)], 0.5)


def frames(n: int, h: int = 100, w: int = 200) -> list[Frame]:
    return [Frame(float(t), np.full((h, w, 3), t, np.uint8)) for t in range(n)]


def cameras(zones: dict[str, list[tuple[float, float]]], digest: str = "cafe00000000") -> Cameras:
    dark = Camera(id="dark", reference="dark.png", zones=zones)
    light = Camera(id="light", reference="light.png")
    refs = {"dark": np.zeros(SIZE[::-1], np.float32), "light": np.full(SIZE[::-1], 200.0)}
    return Cameras(25.0, [dark, light], refs, digest)


def test_inside_tells_points_in_a_polygon_from_points_outside() -> None:
    assert inside(0.95, 0.1, TRIANGLE)
    assert not inside(0.55, 0.9, TRIANGLE)
    assert not inside(0.2, 0.1, TRIANGLE)


def test_a_clip_goes_to_the_camera_with_the_closest_reference() -> None:
    cams = cameras({})
    assert cams.match(np.zeros((90, 160, 3), np.uint8)) is cams.cameras[0]
    assert cams.match(np.full((90, 160, 3), 190, np.uint8)) is cams.cameras[1]
    assert cams.match(np.full((90, 160, 3), 100, np.uint8)) is None


def test_a_person_counts_only_when_their_feet_are_in_the_zone() -> None:
    outside, standing_in, unsure = [5, 0, 15, 90, 0.9], [85, 0, 95, 10, 0.95], [85, 0, 95, 10, 0.5]
    detector = ScriptedDetector([[outside], [standing_in, unsure], [[85, 0, 95, 10, 0.8]]])
    camera = Camera(id="cam", reference="cam.png", zones={"R1": TRIANGLE})

    res = zone_check(detector, camera, "R1", frames(3), ZoneSpec(min_score=0.7, pad=0.0))

    assert detector.shapes == [(100, 100, 3)] * 3  # only the zone's bounding box is searched
    assert (res.rule_id, res.verdict.violation) == ("R1", True)
    assert (res.verdict.start_s, res.verdict.end_s) == (1.0, 2.0)
    assert res.verdict.explanation == "person in the R1 zone at 1, 2 s"
    assert json.loads(res.raw) == {
        "camera": "cam",
        "zone": "R1",
        "people": [
            [0.0, 0.55, 0.9, 0.9, False],
            [1.0, 0.95, 0.1, 0.95, True],
            [2.0, 0.95, 0.1, 0.8, True],
        ],
    }
    assert (res.usage.calls, res.usage.latency_s, res.usage.prompt_tokens) == (3, 1.5, 0)


def test_nobody_in_the_zone_clears_the_rule() -> None:
    camera = Camera(id="cam", reference="cam.png", zones={"R1": TRIANGLE})
    res = zone_check(ScriptedDetector([[]]), camera, "R1", frames(2), ZoneSpec(min_score=0.7))
    assert not res.verdict.violation
    assert res.verdict.explanation == "no person in the R1 zone"


def test_detections_are_cached_and_replayed(tmp_path: Path) -> None:
    store = VLMCache(tmp_path / "c.sqlite")
    inner = ScriptedDetector([[[1, 2, 3, 4, 0.9]]])
    image = np.zeros((10, 10, 3), np.uint8)
    cached = CachedDetector(inner, store, "record")
    first, again = cached.detect(image), cached.detect(image)
    assert first.boxes == again.boxes == [[1, 2, 3, 4, 0.9]]
    assert (len(inner.shapes), cached.model_calls, cached.cache_hits) == (1, 1, 1)

    replay = CachedDetector(ScriptedDetector([[]]), store, "replay")
    assert replay.detect(image).boxes == [[1, 2, 3, 4, 0.9]]
    with pytest.raises(ReplayMiss):
        replay.detect(np.ones((10, 10, 3), np.uint8))


def test_the_dataset_cameras_load_with_zones_for_known_rules() -> None:
    cams = load_cameras(CONFIG / "cameras.yaml")
    ids = {r.id for r in load_rules(CONFIG / "rules.yaml")}
    assert [c.id for c in cams.cameras] == ["aisle-wide", "press", "forklift"]
    for cam in cams.cameras:
        assert cams.refs[cam.id].shape == SIZE[::-1]
        assert set(cam.zones) <= ids
        assert all(0 <= v <= 1 for poly in cam.zones.values() for p in poly for v in p)
    assert len(cams.digest) == 12


RULES = [
    Rule(id="R1", title="walkway", question="walkway?", labels=["Safe Walkway Violation"]),
    Rule(id="R4", title="overload", question="overload?", labels=["Carrying Overload"]),
]


class FlagsAll:
    model = "vlm"
    params: dict[str, object] = {}

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def ask(self, images: list[npt.NDArray[np.uint8]], prompt: str) -> VLMResponse:
        self.prompts.append(prompt)
        if "bbox_2d" in prompt:
            return VLMResponse('{"bbox_2d": [10, 10, 50, 50]}', 1, 1, 0.1)
        if "yes or no" in prompt:
            return VLMResponse("Yes.", 1, 1, 0.1)
        return VLMResponse('{"violation": true, "start_s": 0, "end_s": 1}', 1, 1, 0.1)


def test_a_zoned_rule_is_checked_by_the_detector_and_never_asked_or_rechecked(
    wide_video: Path, tmp_path: Path
) -> None:
    vlm = FlagsAll()
    detector = ScriptedDetector([[[10, 10, 20, 170, 0.9]]])
    cams = cameras({"R1": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]})
    label = ClipLabel("c1", wide_video.name, "test", "Safe Walkway Violation", "R1", True)
    config = RunConfig(
        model="vlm",
        fps=1.0,
        max_frames=3,
        split="test",
        zones="z1",
        cameras=cams.digest,
        recheck="r3",
    )
    run = run_pipeline(
        [label], RULES, vlm, wide_video.parent, config, detector=detector, cameras=cams
    )

    clip = run.clips[0]
    assert clip.camera == "dark"
    assert [r.rule_id for r in clip.results] == ["R1", "R4"]
    assert clip.results[0].verdict.violation
    assert json.loads(clip.results[0].raw)["camera"] == "dark"
    assert not any("walkway?" in p or "grey floor" in p for p in vlm.prompts)
    assert any("overload?" in p for p in vlm.prompts)
    assert len(detector.shapes) == 3

    save_run(run, tmp_path / "run.json")
    loaded = load_run(tmp_path / "run.json")
    assert loaded.clips[0].camera == "dark"
    assert "- zones `z1`: camera found for 1 of 1 clips (dark 1);" in render_report(loaded, 10)
    assert method(loaded.config) == "pipeline + zones `z1` + recheck `r3`"

    other = cameras({}, "beef00000000")
    with pytest.raises(ValueError, match="cameras changed"):
        run_pipeline(
            [label], RULES, vlm, wide_video.parent, config, detector=detector, cameras=other
        )


def test_a_run_without_zones_keeps_its_old_id() -> None:
    from sop_video_agent.pipeline import digest

    cfg = RunConfig(model="m", fps=1.0, max_frames=8, split="train")
    old = {
        k: v
        for k, v in cfg.__dict__.items()
        if k
        not in ("agent", "max_steps", "recheck", "zones", "cameras", "max_tokens", "temperature")
    }
    assert cfg.digest() == digest(old)
