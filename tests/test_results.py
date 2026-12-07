import json
from pathlib import Path

import numpy as np
import pytest

from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.pipeline import RunConfig, run_pipeline, save_run
from sop_video_agent.results import publish
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import VLMResponse

RULES = [Rule(id="R4", title="overload", question="overload?", labels=["x"])]
README = "# Title\n\nIntro.\n\n<!-- results:begin -->\nold\n<!-- results:end -->\n\nOutro.\n"


class FlagAll:
    model = "fake"
    params: dict[str, object] = {}

    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        return VLMResponse(json.dumps({"violation": True, "explanation": "x"}), 50, 5, 1.0)


def make_runs(video: Path, folder: Path) -> tuple[str, str]:
    clips = [
        ClipLabel("u", video.name, "train", "Carrying Overload with Forklift", "R4", True),
        ClipLabel("s", video.name, "train", "Safe Carrying", "R4", False),
    ]
    ids = []
    for side in (640, 1024):
        config = RunConfig(model="fake", fps=1.0, max_frames=3, split="train", max_side=side)
        run = run_pipeline(clips, RULES, FlagAll(), video.parent, config)
        save_run(run, folder / f"{run.run_id}.json")
        ids.append(run.run_id)
    return ids[0], ids[1]


def setup(video: Path, tmp_path: Path) -> tuple[Path, Path, str, str]:
    results = tmp_path / "results"
    results.mkdir()
    a, b = make_runs(video, results)
    (results / "cassettes").mkdir()
    for rid in (a, b):
        (results / "cassettes" / f"{rid}.jsonl").write_text("", encoding="utf-8")
    (results / "benchmark.yaml").write_text(
        f'runs: ["{a}", "{b}"]\ncomparisons:\n  - ["{a}", "{b}"]\n', encoding="utf-8"
    )
    readme = tmp_path / "README.md"
    readme.write_text(README, encoding="utf-8")
    return results, readme, a, b


def test_publish_renders_reports_comparisons_and_the_readme_table(
    sample_video: Path, tmp_path: Path
) -> None:
    results, readme, a, b = setup(sample_video, tmp_path)
    publish(results, readme, boot_n=50)
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# Title\n\nIntro.\n\n<!-- results:begin -->\n")
    assert text.endswith("<!-- results:end -->\n\nOutro.\n")
    assert "old" not in text
    assert f"[{a}](results/{a}.md)" in text
    assert f"[{a} → {b}](results/compare-{a}-{b}.md)" in text
    assert "max_side 640 → 1024" in text
    assert (results / f"{a}.md").exists()
    assert (results / f"compare-{a}-{b}.md").exists()

    publish(results, readme, boot_n=50)
    assert readme.read_text(encoding="utf-8") == text


def test_publish_removes_reports_of_runs_no_longer_listed(
    sample_video: Path, tmp_path: Path
) -> None:
    results, readme, a, b = setup(sample_video, tmp_path)
    publish(results, readme, boot_n=50)
    (results / "benchmark.yaml").write_text(f'runs: ["{a}"]\n', encoding="utf-8")
    publish(results, readme, boot_n=50)
    assert sorted(p.name for p in results.glob("*.md")) == [f"{a}.md"]


def test_publish_rejects_a_file_that_holds_another_run(sample_video: Path, tmp_path: Path) -> None:
    results, readme, a, b = setup(sample_video, tmp_path)
    (results / f"{a}.json").rename(results / "zzz.json")
    (results / "benchmark.yaml").write_text('runs: ["zzz"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match=f"zzz.json holds run {a}"):
        publish(results, readme, boot_n=50)


def test_publish_needs_a_cassette_for_every_run(sample_video: Path, tmp_path: Path) -> None:
    results, readme, a, b = setup(sample_video, tmp_path)
    (results / "cassettes" / f"{b}.jsonl").unlink()
    with pytest.raises(ValueError, match=f"no cassette for {b}"):
        publish(results, readme, boot_n=50)


def test_publish_needs_the_readme_markers(sample_video: Path, tmp_path: Path) -> None:
    results, readme, a, b = setup(sample_video, tmp_path)
    readme.write_text("# Title\n", encoding="utf-8")
    with pytest.raises(ValueError, match="results:begin"):
        publish(results, readme, boot_n=50)


def test_publish_scores_with_the_label_table(sample_video: Path, tmp_path: Path) -> None:
    from sop_video_agent.truth import TruthTable, VideoTruth, save_truth

    results, readme, a, b = setup(sample_video, tmp_path)
    videos = [
        VideoTruth("v1", ["u"], "train", ["Carrying Overload with Forklift"], {"R4": True}),
        VideoTruth("v2", ["s"], "train", ["Safe Carrying"], {"R4": False}),
    ]
    save_truth(videos, tmp_path / "eval" / "labels.jsonl")
    (results / "benchmark.yaml").write_text(
        f'labels: "../eval/labels.jsonl"\nruns: ["{a}"]\n', encoding="utf-8"
    )
    publish(results, readme, boot_n=50)
    text = readme.read_text(encoding="utf-8")
    assert f"[eval/labels.jsonl](eval/labels.jsonl) `{TruthTable(videos).digest()}`" in text
    assert "| 2 dev videos |" in text
    assert "labels: per video" in (results / f"{a}.md").read_text(encoding="utf-8")


def test_the_table_names_the_method_of_each_run(sample_video: Path, tmp_path: Path) -> None:
    from sop_video_agent.results import method

    results, readme, a, b = setup(sample_video, tmp_path)
    publish(results, readme, boot_n=50)
    text = readme.read_text(encoding="utf-8")
    assert "| Run | Method | Prompt |" in text
    assert f"| [{a}](results/{a}.md) | pipeline | `v1` |" in text

    base = RunConfig(model="m", fps=1.0, max_frames=3, split="train")
    assert method(base) == "pipeline"
    assert method(RunConfig(**{**base.__dict__, "recheck": "r1"})) == "pipeline + recheck `r1`"
    assert method(RunConfig(**{**base.__dict__, "agent": "a3"})) == "agent `a3`"
