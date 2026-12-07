"""Rules checked by where people stand: a person detector plus a floor zone per camera.

The VLM cannot tell reliably whether someone's feet are on the grey aisle or the green
lane, and it misses people far down the aisle. A fixed camera's zones are drawn once.
"""

import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt
import yaml
from PIL import Image
from pydantic import BaseModel

from sop_video_agent.cache import KeyLocks, ReplayMiss, VLMCache
from sop_video_agent.check import CheckResult, Usage, Verdict
from sop_video_agent.ingest import Frame

SIZE = (64, 36)  # reference thumbnails, width x height

Polygon = list[tuple[float, float]]


@dataclass(frozen=True)
class ZoneSpec:
    min_score: float
    pad: float = 0.03  # searched area around the zone, as a share of the frame


ZONES = {"z1": ZoneSpec(min_score=0.7)}


@dataclass(frozen=True)
class Detections:
    boxes: list[list[float]]  # x0, y0, x1, y1, score in pixels of the searched image
    latency_s: float


class Detector(Protocol):
    model: str
    params: dict[str, object]

    def detect(self, image: npt.NDArray[np.uint8]) -> Detections: ...


class Camera(BaseModel):
    id: str
    reference: str
    zones: dict[str, Polygon] = {}


@dataclass(frozen=True)
class Cameras:
    max_diff: float
    cameras: list[Camera]
    refs: dict[str, npt.NDArray[np.float32]]
    digest: str

    def match(self, image: npt.NDArray[np.uint8]) -> Camera | None:
        """The camera whose reference is closest to this frame, if close enough."""
        small = thumbnail(image)
        best = min(self.cameras, key=lambda c: float(np.abs(self.refs[c.id] - small).mean()))
        diff = float(np.abs(self.refs[best.id] - small).mean())
        return best if diff <= self.max_diff else None


def thumbnail(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
    grey = Image.fromarray(image).convert("L").resize(SIZE, Image.Resampling.BOX)
    return np.asarray(grey, dtype=np.float32)


def load_cameras(path: Path) -> Cameras:
    text = path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    cams = [Camera(**c) for c in raw["cameras"]]
    h = hashlib.sha256(text.encode())
    refs = {}
    for cam in cams:
        data = (path.parent / cam.reference).read_bytes()
        h.update(b"\0" + data)
        refs[cam.id] = np.asarray(Image.open(path.parent / cam.reference).convert("L"), np.float32)
    return Cameras(float(raw["max_diff"]), cams, refs, h.hexdigest()[:12])


def inside(x: float, y: float, poly: Polygon) -> bool:
    hit = False
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1], strict=True):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def _search_area(poly: Polygon, w: int, h: int, pad: float) -> tuple[int, int, int, int]:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return (
        max(0, math.floor((min(xs) - pad) * w)),
        max(0, math.floor((min(ys) - pad) * h)),
        min(w, math.ceil((max(xs) + pad) * w)),
        min(h, math.ceil((max(ys) + pad) * h)),
    )


def zone_check(
    detector: Detector, camera: Camera, rule_id: str, frames: list[Frame], spec: ZoneSpec
) -> CheckResult:
    poly = camera.zones[rule_id]
    people: list[list[object]] = []
    hits: list[float] = []
    latency = 0.0
    for frame in frames:
        h, w = frame.image.shape[:2]
        x0, y0, x1, y1 = _search_area(poly, w, h, spec.pad)
        found = detector.detect(frame.image[y0:y1, x0:x1])
        latency += found.latency_s
        for bx0, _, bx1, by1, score in found.boxes:
            if score < spec.min_score:
                continue
            # feet: bottom middle of the box
            fx, fy = (x0 + (bx0 + bx1) / 2) / w, (y0 + by1) / h
            here = inside(fx, fy, poly)
            people.append([frame.t, round(fx, 3), round(fy, 3), round(score, 2), here])
            if here:
                hits.append(frame.t)
    times = sorted(set(hits))
    if times:
        said = f"person in the {rule_id} zone at {', '.join(f'{t:g}' for t in times)} s"
        verdict = Verdict(True, times[0], times[-1], said, False)
    else:
        verdict = Verdict(False, None, None, f"no person in the {rule_id} zone", False)
    raw = json.dumps({"camera": camera.id, "zone": rule_id, "people": people})
    return CheckResult(rule_id, verdict, Usage(0, 0, latency, calls=len(frames)), raw)


def detect_key(model: str, params: dict[str, object], image: npt.NDArray[np.uint8]) -> str:
    h = hashlib.sha256(b"detect\0")
    h.update(model.encode())
    h.update(b"\0" + json.dumps(params, sort_keys=True).encode())
    h.update(b"\0" + str(image.shape).encode() + np.ascontiguousarray(image).tobytes())
    return h.hexdigest()


class CachedDetector:
    def __init__(self, inner: Detector, cache: VLMCache, mode: Literal["record", "replay"]) -> None:
        self.model = inner.model
        self.params = inner.params
        self._inner = inner
        self._cache = cache
        self._mode = mode
        self._lock = threading.Lock()
        self._key_locks = KeyLocks()
        self.model_calls = 0
        self.cache_hits = 0

    def detect(self, image: npt.NDArray[np.uint8]) -> Detections:
        key = detect_key(self.model, self.params, image)
        with self._key_locks(key):
            hit = self._cache.get_raw(key)
            if hit is not None:
                with self._lock:
                    self.cache_hits += 1
                return Detections(hit["boxes"], hit["latency_s"])
            if self._mode == "replay":
                raise ReplayMiss(key)
            found = self._inner.detect(image)
            self._cache.put_raw(key, {"boxes": found.boxes, "latency_s": found.latency_s})
        with self._lock:
            self.model_calls += 1
        return found


class TorchDetector:
    """People found by torchvision's Faster R-CNN (COCO), on CPU. Loads on first use."""

    model = "torchvision/fasterrcnn_resnet50_fpn_v2"

    def __init__(self, min_size: int = 800, floor: float = 0.3) -> None:
        self.params: dict[str, object] = {
            "weights": "COCO_V1",
            "min_size": min_size,
            "max_size": 1333,
            "floor": floor,
        }
        self._net: Any = None
        self._lock = threading.Lock()

    def detect(self, image: npt.NDArray[np.uint8]) -> Detections:
        import torch
        from torchvision.transforms.functional import to_tensor

        with self._lock:  # one inference at a time: it already uses every core
            net = self._load()
            start = time.perf_counter()
            with torch.no_grad():
                out = net([to_tensor(image)])[0]
            latency = time.perf_counter() - start
        floor = float(self.params["floor"])  # type: ignore[arg-type]
        boxes = [
            [*(round(float(v), 1) for v in box), round(float(score), 3)]
            for box, score, label in zip(out["boxes"], out["scores"], out["labels"], strict=True)
            if int(label) == 1 and float(score) >= floor  # COCO label 1 is person
        ]
        return Detections(boxes, round(latency, 3))

    def _load(self) -> Any:
        if self._net is None:
            from torchvision.models.detection import (
                FasterRCNN_ResNet50_FPN_V2_Weights,
                fasterrcnn_resnet50_fpn_v2,
            )

            self._net = fasterrcnn_resnet50_fpn_v2(
                weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                min_size=self.params["min_size"],
                max_size=self.params["max_size"],
            ).eval()
        return self._net
