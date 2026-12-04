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
