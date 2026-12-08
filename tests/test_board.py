import io
import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sop_video_agent import api
from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.pipeline import RunConfig, run_pipeline, save_run
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import VLMResponse

RULES = [Rule(id="R4", title="overload", question="overload?", labels=["x"])]


class Answer:
    model = "fake"
    params: dict[str, object] = {}

    def __init__(self, flag: bool) -> None:
        self.flag = flag

    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        reply = {"violation": self.flag, "explanation": "seen" if self.flag else "clear"}
        return VLMResponse(json.dumps(reply), 50, 5, 1.0)


def make_results(video: Path, folder: Path) -> list[str]:
    clips = [
        ClipLabel("u", video.name, "train", "Carrying Overload with Forklift", "R4", True),
        ClipLabel("s", video.name, "train", "Safe Carrying", "R4", False),
    ]
    ids = []
    for flag, side in ((True, 640), (False, 1024)):
        config = RunConfig(model="fake", fps=1.0, max_frames=3, split="train", max_side=side)
        run = run_pipeline(clips, RULES, Answer(flag), video.parent, config)
        save_run(run, folder / f"{run.run_id}.json")
        ids.append(run.run_id)
    (folder / "benchmark.yaml").write_text(f'runs: ["{ids[0]}", "{ids[1]}"]\n', encoding="utf-8")
    return ids


@pytest.fixture
def board(sample_video: Path, tmp_path: Path) -> Iterator[tuple[TestClient, list[str]]]:
    ids = make_results(sample_video, tmp_path)
    api.board.configure(tmp_path, data=sample_video.parent)
    yield TestClient(api.app), ids


def test_runs_lists_the_benchmark_runs_with_their_scores(
    board: tuple[TestClient, list[str]],
) -> None:
    client, (flag_all, flag_none) = board
    res = client.get("/api/runs")
    assert res.status_code == 200
    runs = res.json()
    assert [r["run_id"] for r in runs] == [flag_all, flag_none]
    first = runs[0]
    assert first["method"] == "pipeline"
    assert first["max_side"] == 640
    assert first["split"] == "dev"
    assert first["units"] == 2
    assert first["f1"] == [{"rule": "R4", "f1": pytest.approx(2 / 3)}]
    assert first["mean_f1"] == pytest.approx(2 / 3)
    assert first["false_alarms"] == 1.0
    assert runs[1]["false_alarms"] == 0.0
    assert runs[1]["mean_f1"] == 0.0


def test_runs_is_empty_without_a_benchmark(tmp_path: Path) -> None:
    api.board.configure(tmp_path, data=tmp_path)
    res = TestClient(api.app).get("/api/runs")
    assert res.status_code == 200
    assert res.json() == []


def test_compare_gives_b_minus_a_per_metric_with_a_ci(
    board: tuple[TestClient, list[str]],
) -> None:
    client, (flag_all, flag_none) = board
    res = client.get("/api/compare", params={"a": flag_all, "b": flag_none})
    assert res.status_code == 200
    body = res.json()
    assert (body["a"], body["b"]) == (flag_all, flag_none)
    assert (body["units"], body["unit"], body["resampled"]) == (2, "clips", "clips")
    assert body["resampled_units"] == 2
    assert body["changed"] == ["max_side 640 → 1024"]
    by_name = {m["name"]: m for m in body["metrics"]}
    assert list(by_name) == ["R4 precision", "R4 recall", "R4 F1", "false-alarm rate"]
    fa = by_name["false-alarm rate"]
    assert (fa["a"], fa["b"], fa["diff"]) == (1.0, 0.0, -1.0)
    assert fa["higher_is_better"] is False
    assert fa["lo"] <= fa["diff"] <= fa["hi"]
    recall = by_name["R4 recall"]
    assert (recall["a"], recall["b"], recall["higher_is_better"]) == (1.0, 0.0, True)
    assert recall["change"] in {"better", "worse", "no clear difference"}


def test_compare_says_which_run_is_unknown(board: tuple[TestClient, list[str]]) -> None:
    client, (flag_all, _) = board
    res = client.get("/api/compare", params={"a": flag_all, "b": "nope"})
    assert res.status_code == 404
    assert "nope" in res.json()["detail"]


def test_verdicts_lists_the_clip_rules_where_a_and_b_disagree_broken_first(
    board: tuple[TestClient, list[str]],
) -> None:
    client, (flag_all, flag_none) = board
    res = client.get("/api/verdicts", params={"a": flag_all, "b": flag_none})
    assert res.status_code == 200
    assert res.json() == [
        {
            "clip_id": "u",
            "label": "Carrying Overload with Forklift",
            "duration_s": pytest.approx(5.0, abs=0.2),
            "rule": "R4",
            "truth": True,
            "a": True,
            "b": False,
            "status": "broke",
        },
        {
            "clip_id": "s",
            "label": "Safe Carrying",
            "duration_s": pytest.approx(5.0, abs=0.2),
            "rule": "R4",
            "truth": False,
            "a": True,
            "b": False,
            "status": "fixed",
        },
    ]


def test_verdicts_is_empty_for_a_run_against_itself(board: tuple[TestClient, list[str]]) -> None:
    client, (flag_all, _) = board
    res = client.get("/api/verdicts", params={"a": flag_all, "b": flag_all})
    assert res.json() == []


def test_clip_gives_each_rules_truth_and_both_runs_answers(
    board: tuple[TestClient, list[str]],
) -> None:
    client, (flag_all, flag_none) = board
    res = client.get("/api/clip", params={"a": flag_all, "b": flag_none, "clip": "u"})
    assert res.status_code == 200
    body = res.json()
    assert body["clip_id"] == "u"
    assert body["label"] == "Carrying Overload with Forklift"
    assert body["duration_s"] > 0
    [r4] = body["rules"]
    assert (r4["rule"], r4["truth"]) == ("R4", True)
    assert (r4["a"]["violation"], r4["a"]["explanation"]) == (True, "seen")
    assert (r4["b"]["violation"], r4["b"]["explanation"]) == (False, "clear")
    assert r4["a"]["latency_s"] == 1.0


def test_clip_says_which_clip_is_unknown(board: tuple[TestClient, list[str]]) -> None:
    client, (flag_all, flag_none) = board
    res = client.get("/api/clip", params={"a": flag_all, "b": flag_none, "clip": "zz"})
    assert res.status_code == 404
    assert "zz" in res.json()["detail"]


def test_frame_gives_a_jpeg_of_the_clip_at_a_time_and_width(
    board: tuple[TestClient, list[str]],
) -> None:
    client, _ = board
    res = client.get("/api/frame", params={"clip": "u", "t": 0.5, "w": 32})
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(res.content)).size == (32, 24)


def test_frame_says_the_dataset_is_missing(
    board: tuple[TestClient, list[str]], tmp_path: Path
) -> None:
    client, _ = board
    api.board.data = tmp_path / "nowhere"
    res = client.get("/api/frame", params={"clip": "u", "t": 0})
    assert res.status_code == 404
    assert "dataset" in res.json()["detail"]
