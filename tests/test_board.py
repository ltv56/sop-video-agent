import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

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
    api.board.configure(tmp_path)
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
    api.board.configure(tmp_path)
    res = TestClient(api.app).get("/api/runs")
    assert res.status_code == 200
    assert res.json() == []
