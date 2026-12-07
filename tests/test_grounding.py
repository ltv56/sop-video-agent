import pytest

from sop_video_agent.grounding import crop_region, parse_box, qwen_input_size, to_native


def test_qwen_resizes_to_multiples_of_28() -> None:
    assert qwen_input_size(1024, 576) == (1036, 588)
    assert qwen_input_size(320, 180) == (308, 168)
    assert qwen_input_size(10, 10) == (56, 56)


@pytest.mark.parametrize(
    "text",
    [
        '{"bbox_2d": [10, 20, 30, 40]}',
        '```json\n[{"bbox_2d": [10, 20.0, 30, 40], "label": "door"}]\n```',
    ],
)
def test_parse_box_reads_the_first_box(text: str) -> None:
    assert parse_box(text) == (10.0, 20.0, 30.0, 40.0)


@pytest.mark.parametrize(
    "text", ['{"bbox_2d": null}', "no door here", '{"bbox_2d": [30, 20, 10, 40]}']
)
def test_parse_box_rejects_missing_or_empty_boxes(text: str) -> None:
    assert parse_box(text) is None


def test_boxes_map_back_to_the_native_frame() -> None:
    native = to_native((154, 84, 231, 126), (308, 168), (320, 180))
    assert native == pytest.approx((160, 90, 240, 135))


def test_crop_region_pads_grows_and_stays_inside_the_frame() -> None:
    assert crop_region((900, 500, 1100, 700), 1920, 1080) == (850, 450, 1150, 750)
    assert crop_region((160, 90, 240, 135), 320, 180) == (88, 0, 312, 180)
    assert crop_region((0, 0, 10, 10), 100, 50) == (0, 0, 100, 50)
