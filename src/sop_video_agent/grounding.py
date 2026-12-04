"""Boxes from Qwen2.5-VL grounding answers, mapped back to the native frame.

Qwen2.5-VL answers with absolute pixel coordinates in the image it actually read:
the image we sent, resized by its processor to multiples of 28.
"""

import math
import re

Box = tuple[float, float, float, float]
Region = tuple[int, int, int, int]

# Qwen2.5-VL preprocessor defaults: 14 px patches merged 2x2, pixel bounds per image.
FACTOR = 28
MIN_PIXELS = 3136
MAX_PIXELS = 12845056

CROP_MARGIN = 0.25
MIN_CROP_SIDE = 224

_BOX = re.compile(r'"bbox_2d"\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)')


def qwen_input_size(width: int, height: int) -> tuple[int, int]:
    """The size Qwen2.5-VL's processor resizes an image to (its smart_resize)."""
    h = max(FACTOR, round(height / FACTOR) * FACTOR)
    w = max(FACTOR, round(width / FACTOR) * FACTOR)
    if h * w > MAX_PIXELS:
        beta = math.sqrt(height * width / MAX_PIXELS)
        h = math.floor(height / beta / FACTOR) * FACTOR
        w = math.floor(width / beta / FACTOR) * FACTOR
    elif h * w < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h = math.ceil(height * beta / FACTOR) * FACTOR
        w = math.ceil(width * beta / FACTOR) * FACTOR
    return w, h


def parse_box(text: str) -> Box | None:
    match = _BOX.search(text)
    if match is None:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in match.groups())
    except ValueError:
        return None
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def to_native(box: Box, seen: tuple[int, int], native: tuple[int, int]) -> Box:
    sx, sy = native[0] / seen[0], native[1] / seen[1]
    return (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)


def _span(lo: float, hi: float, size: int, min_len: int) -> tuple[int, int]:
    if hi - lo < min_len:
        mid = (lo + hi) / 2
        lo, hi = mid - min_len / 2, mid + min_len / 2
    if lo < 0:
        lo, hi = 0, hi - lo
    if hi > size:
        lo, hi = lo - (hi - size), size
    return max(0, round(lo)), min(size, round(hi))


def crop_region(box: Box, width: int, height: int) -> Region:
    """The box with a margin for context, at least MIN_CROP_SIDE, inside the frame."""
    x1, y1, x2, y2 = box
    pad = CROP_MARGIN * max(x2 - x1, y2 - y1)
    left, right = _span(x1 - pad, x2 + pad, width, MIN_CROP_SIDE)
    top, bottom = _span(y1 - pad, y2 + pad, height, MIN_CROP_SIDE)
    return left, top, right, bottom
