from pathlib import Path
from typing import Any

import pytest

from sop_video_agent import cli
from sop_video_agent.pipeline import RunConfig, RunResult


def config_for(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *options: str) -> RunConfig:
    seen: list[RunConfig] = []

    def fake_run(*args: Any, **kwargs: Any) -> RunResult:
        seen.append(args[4])
        return RunResult(args[4].digest(), args[4], [])

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    (tmp_path / "manifest.jsonl").write_text("", encoding="utf-8")
    paths = ["--cache", str(tmp_path / "c.sqlite"), "--out", str(tmp_path / "runs")]
    cli.main(["--root", str(tmp_path), "run", "--model", "m", *paths, *options])
    return seen[0]


def test_run_options_reach_the_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = config_for(
        monkeypatch, tmp_path, "--prompt", "v3", "--max-side", "1024", "--workers", "4"
    )
    assert (cfg.prompt_version, cfg.max_side, cfg.workers, cfg.ask) == ("v3", 1024, 4, "per-rule")


def test_ask_all_is_not_labelled_with_a_per_rule_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = config_for(monkeypatch, tmp_path, "--ask", "all", "--prompt", "v3")
    assert (cfg.ask, cfg.prompt_version) == ("all", "all")


def test_per_label_picks_a_sorted_stratified_subset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from sop_video_agent.behaviours import ClipLabel, write_manifest

    clips = [
        ClipLabel(f"{label[0]}{i}", f"{label[0]}{i}.mp4", "train", label, "R4", label == "Overload")
        for label in ("Overload", "Safe")
        for i in range(3)
    ]
    write_manifest(clips, tmp_path / "manifest.jsonl")
    seen: list[list[str]] = []

    def fake_run(*args: Any, **kwargs: Any) -> RunResult:
        seen.append([lab.clip_id for lab in args[0]])
        return RunResult(args[4].digest(), args[4], [])

    monkeypatch.setattr(cli, "run_pipeline", fake_run)
    paths = ["--cache", str(tmp_path / "c.sqlite"), "--out", str(tmp_path / "runs")]
    argv = ["--root", str(tmp_path), "run", "--model", "m", "--split", "train", *paths]
    cli.main([*argv, "--per-label", "2", "--seed", "3"])
    cli.main([*argv, "--per-label", "2", "--seed", "3"])
    assert seen[0] == seen[1] == sorted(seen[0])
    assert len(seen[0]) == 4
    assert sum(c.startswith("O") for c in seen[0]) == 2


def test_run_file_records_how_it_was_made(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from sop_video_agent.pipeline import load_run

    config_for(monkeypatch, tmp_path)
    meta = load_run(next((tmp_path / "runs").glob("*.json"))).meta
    assert meta.mode == "record"
    assert meta.started_at.endswith("+00:00")
