from pathlib import Path
from typing import Any

import pytest

from sop_video_agent import cli
from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.pipeline import ClipRun, RunConfig, RunResult, resolve_config


class FakePipeline:
    def __init__(self) -> None:
        self.configs: list[RunConfig] = []
        self.clips: list[list[str]] = []

    def __call__(self, labels: list[ClipLabel], rules: Any, *args: Any, **kw: Any) -> RunResult:
        self.configs.append(args[2])
        self.clips.append([lab.clip_id for lab in labels])
        config = resolve_config(args[2], rules, labels)
        return RunResult(config.digest(), config, [])


def run_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *options: str) -> FakePipeline:
    fake = FakePipeline()
    monkeypatch.setattr(cli, "run_pipeline", fake)
    manifest = tmp_path / "manifest.jsonl"
    if not manifest.exists():
        manifest.write_text("", encoding="utf-8")
    paths = ["--cache", str(tmp_path / "c.sqlite"), "--out", str(tmp_path / "runs")]
    cli.main(["--root", str(tmp_path), "run", "--model", "m", *paths, *options])
    return fake


def test_run_options_reach_the_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    options = ("--prompt", "v3", "--max-side", "1024", "--workers", "4")
    cfg = run_cli(monkeypatch, tmp_path, *options).configs[0]
    assert (cfg.prompt_version, cfg.max_side, cfg.workers, cfg.ask) == ("v3", 1024, 4, "per-rule")


def test_ask_all_is_not_labelled_with_a_per_rule_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = run_cli(monkeypatch, tmp_path, "--ask", "all", "--prompt", "v3").configs[0]
    assert (cfg.ask, cfg.prompt_version) == ("all", "all")


def test_per_label_picks_a_sorted_stratified_subset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from sop_video_agent.behaviours import write_manifest

    clips = [
        ClipLabel(f"{label[0]}{i}", f"{label[0]}{i}.mp4", "train", label, "R4", label == "Overload")
        for label in ("Overload", "Safe")
        for i in range(3)
    ]
    write_manifest(clips, tmp_path / "manifest.jsonl")
    options = ("--split", "train", "--per-label", "2", "--seed", "3", "--overwrite")
    first = run_cli(monkeypatch, tmp_path, *options).clips[0]
    second = run_cli(monkeypatch, tmp_path, *options).clips[0]
    assert first == second == sorted(first)
    assert len(first) == 4
    assert sum(c.startswith("O") for c in first) == 2


def test_run_file_records_how_it_was_made(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from sop_video_agent.pipeline import load_run

    run_cli(monkeypatch, tmp_path)
    meta = load_run(next((tmp_path / "runs").glob("*.json"))).meta
    assert meta.mode == "record"
    assert meta.started_at.endswith("+00:00")


def test_run_refuses_to_overwrite_a_saved_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_cli(monkeypatch, tmp_path)
    saved = next((tmp_path / "runs").glob("*.json"))
    before = saved.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists"):
        run_cli(monkeypatch, tmp_path, "--mode", "replay")
    assert saved.read_text(encoding="utf-8") == before
    assert run_cli(monkeypatch, tmp_path, "--overwrite").configs


def test_compare_rejects_runs_over_different_clips(tmp_path: Path) -> None:
    from sop_video_agent.pipeline import save_run

    config = RunConfig(model="m", fps=1.0, max_frames=8, split="test")
    for name, clip in (("a", "c1"), ("b", "c2")):
        label = ClipLabel(clip, f"{clip}.mp4", "test", "Safe Carrying", "R4", False)
        save_run(RunResult(name, config, [ClipRun(label, 5.0, [])]), tmp_path / f"{name}.json")
    with pytest.raises(SystemExit, match="same clips"):
        cli.main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json")])


def test_report_is_written_next_to_the_run(tmp_path: Path) -> None:
    from sop_video_agent.pipeline import save_run

    config = RunConfig(model="m", fps=1.0, max_frames=8, split="test")
    label = ClipLabel("c1", "c1.mp4", "test", "Safe Carrying", "R4", False)
    save_run(RunResult("abc", config, [ClipRun(label, 5.0, [])]), tmp_path / "abc.json")
    cli.main(["report", str(tmp_path / "abc.json")])
    assert (tmp_path / "abc.md").read_text(encoding="utf-8").startswith("# Run abc")


def test_eval_command_publishes_results(tmp_path: Path) -> None:
    from sop_video_agent.pipeline import save_run

    results = tmp_path / "results"
    config = RunConfig(model="m", fps=1.0, max_frames=8, split="train")
    label = ClipLabel("c1", "c1.mp4", "train", "Safe Carrying", "R4", False)
    save_run(RunResult("abc", config, [ClipRun(label, 5.0, [])]), results / "abc.json")
    (results / "cassettes").mkdir()
    (results / "cassettes" / "abc.jsonl").write_text("", encoding="utf-8")
    (results / "benchmark.yaml").write_text('runs: ["abc"]\n', encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("<!-- results:begin -->\n<!-- results:end -->\n", encoding="utf-8")
    cli.main(["eval", "--results", str(results), "--readme", str(readme)])
    assert "[abc](results/abc.md)" in readme.read_text(encoding="utf-8")


def test_verify_command_replays_a_saved_run(sample_video: Path, tmp_path: Path) -> None:
    import httpx

    from sop_video_agent.cache import CachedVLM, VLMCache
    from sop_video_agent.pipeline import run_pipeline, save_run
    from sop_video_agent.rules import load_rules
    from sop_video_agent.vlm import OpenAICompatClient

    rules = tmp_path / "rules.yaml"
    rules.write_text(
        "rules:\n  - id: R4\n    title: overload\n    question: overload?\n"
        "    labels: [Carrying Overload with Forklift]\n",
        encoding="utf-8",
    )
    reply = {"choices": [{"message": {"content": '{"violation": false}'}}], "usage": {}}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
    client = OpenAICompatClient("http://model/v1", "m", max_side=320, transport=transport)
    vlm = CachedVLM(client, VLMCache(tmp_path / "c.sqlite"), "record")
    label = ClipLabel("c1", sample_video.name, "train", "Safe Carrying", "R4", False)
    config = RunConfig(model="m", fps=1.0, max_frames=3, split="train", max_side=320)
    save_run(
        run_pipeline([label], load_rules(rules), vlm, sample_video.parent, config),
        tmp_path / "run.json",
    )
    argv = ["--root", str(sample_video.parent), "verify", str(tmp_path / "run.json")]
    argv += ["--rules", str(rules)]

    cli.main([*argv, "--cache", str(tmp_path / "c.sqlite")])
    with pytest.raises(SystemExit, match="no cache"):
        cli.main([*argv, "--cache", str(tmp_path / "missing.sqlite")])
    VLMCache(tmp_path / "empty.sqlite")
    tape = tmp_path / "tapes" / "run.jsonl"
    with pytest.raises(SystemExit, match="not in the cache"):
        cli.main([*argv, "--cache", str(tmp_path / "empty.sqlite"), "--cassette", str(tape)])
    assert not tape.exists()

    with pytest.raises(SystemExit, match="jsonl"):
        cache = str(tmp_path / "c.sqlite")
        cli.main([*argv, "--cache", cache, "--cassette", cache])
    VLMCache(tmp_path / "c.sqlite").put_raw("other run", {"text": "x"})
    cli.main([*argv, "--cache", str(tmp_path / "c.sqlite"), "--cassette", str(tape)])
    assert "other run" not in tape.read_text(encoding="utf-8")
    cli.main([*argv, "--cache", str(tape)])


def test_cache_merge_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from sop_video_agent.cache import VLMCache
    from sop_video_agent.vlm import VLMResponse

    VLMCache(tmp_path / "a.sqlite").put("k1", VLMResponse("x", 1, 1, 1.0))
    VLMCache(tmp_path / "b.sqlite").put("k2", VLMResponse("y", 1, 1, 1.0))
    into = tmp_path / "all.sqlite"
    cli.main(
        ["cache-merge", str(tmp_path / "a.sqlite"), str(tmp_path / "b.sqlite"), "--into", str(into)]
    )
    assert "added 1" in capsys.readouterr().out
    assert VLMCache(into).get("k2") is not None

    VLMCache(tmp_path / "c.sqlite").put("k1", VLMResponse("other", 1, 1, 1.0))
    with pytest.raises(SystemExit, match="1 conflicting"):
        cli.main(["cache-merge", str(tmp_path / "c.sqlite"), "--into", str(into)])


def test_labels_command_builds_the_table_from_the_full_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from sop_video_agent.truth import load_truth

    samples = [
        ("a1", "train", "Safe Walkway Violation", b"x"),
        ("b1", "test", "Unauthorized Intervention", b"x"),
        ("c1", "test", "Safe Carrying", b"y"),
    ]
    (tmp_path / "data").mkdir()
    rows = []
    for clip_id, split, label, data in samples:
        (tmp_path / "data" / f"{clip_id}.mp4").write_bytes(data)
        rows.append(
            {"filepath": f"data/{clip_id}.mp4", "tags": [split], "ground_truth": {"label": label}}
        )
    (tmp_path / "samples.json").write_text(json.dumps({"samples": rows}), encoding="utf-8")
    out = tmp_path / "labels.jsonl"
    shared = tmp_path / "overlaps.jsonl"
    args = ["--root", str(tmp_path), "labels", "--out", str(out), "--overlaps", str(shared)]

    with pytest.raises(SystemExit, match="sva overlaps"):
        cli.main(args)
    shared.write_text(json.dumps({"a": "a1", "b": "c1"}) + "\n", encoding="utf-8")
    cli.main(args)
    videos = load_truth(out).videos
    assert len(videos) == 2
    assert {v.recording for v in videos} == {"a1"}
    printed = capsys.readouterr().out
    assert "3 clips, 2 videos in 1 recordings" in printed
    assert "2 test clips share footage with train" in printed

    (tmp_path / "data" / "c1.mp4").unlink()
    with pytest.raises(SystemExit, match="not downloaded"):
        cli.main(args)


def test_report_can_score_with_a_label_table(tmp_path: Path) -> None:
    from sop_video_agent.pipeline import save_run
    from sop_video_agent.truth import VideoTruth, save_truth

    config = RunConfig(model="m", fps=1.0, max_frames=8, split="test")
    label = ClipLabel("c1", "c1.mp4", "test", "Safe Carrying", "R4", False)
    save_run(RunResult("abc", config, [ClipRun(label, 5.0, [])]), tmp_path / "abc.json")
    save_truth(
        [VideoTruth("v", ["c1"], "test", ["Safe Carrying"], {"R4": False})], tmp_path / "l.jsonl"
    )
    cli.main(["report", str(tmp_path / "abc.json"), "--labels", str(tmp_path / "l.jsonl")])
    assert "labels: per video" in (tmp_path / "abc.md").read_text(encoding="utf-8")


def test_agent_options_reach_the_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = run_cli(monkeypatch, tmp_path, "--agent", "a1", "--max-steps", "5").configs[0]
    assert (cfg.agent, cfg.max_steps) == ("a1", 5)
    plain = run_cli(monkeypatch, tmp_path, "--max-steps", "5", "--overwrite").configs[0]
    assert (plain.agent, plain.max_steps) == ("none", 0)
    with pytest.raises(SystemExit, match="ask all"):
        run_cli(monkeypatch, tmp_path, "--agent", "a1", "--ask", "all")


def test_recheck_option_reaches_the_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert run_cli(monkeypatch, tmp_path, "--recheck", "r1").configs[0].recheck == "r1"
    with pytest.raises(SystemExit, match="drop --recheck"):
        run_cli(monkeypatch, tmp_path, "--agent", "a2", "--recheck", "r1", "--overwrite")


def test_trace_command_shows_the_agent_steps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from sop_video_agent.agent import Step, ToolStep
    from sop_video_agent.check import Usage
    from sop_video_agent.pipeline import save_run

    label = ClipLabel("c1", "c1.mp4", "test", "Safe Carrying", "R4", False)
    steps = [
        Step(
            "",
            [ToolStep("check_rule", '{"rule_id": "R4"}', '{"violation": false}')],
            Usage(1, 1, 1.0),
        ),
        Step("nothing wrong", [], Usage(1, 1, 1.0)),
    ]
    config = RunConfig(model="m", fps=1.0, max_frames=8, split="test", agent="a1", max_steps=4)
    save_run(RunResult("abc", config, [ClipRun(label, 5.0, [], steps)]), tmp_path / "abc.json")
    cli.main(["trace", str(tmp_path / "abc.json"), "c1"])
    out = capsys.readouterr().out
    assert 'check_rule({"rule_id": "R4"}) -> {"violation": false}' in out
    assert "2. model (1.0 s): nothing wrong" in out
    with pytest.raises(SystemExit, match="zz is not in run abc"):
        cli.main(["trace", str(tmp_path / "abc.json"), "zz"])


def test_chat_template_command_adds_tools_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sop_video_agent import chat_template

    monkeypatch.setattr(chat_template, "read_chat_template", lambda model: "{{ messages }}")
    out = tmp_path / "t.jinja"
    cli.main(["chat-template", "--model", "org/vl", "--out", str(out)])
    assert out.read_text(encoding="utf-8") == chat_template.with_tools("{{ messages }}")

    monkeypatch.setattr(
        chat_template, "read_chat_template", lambda model: "{% if tools %}{% endif %}"
    )
    with pytest.raises(SystemExit, match="already handles tools"):
        cli.main(["chat-template", "--model", "org/text", "--out", str(out)])


def test_zones_option_records_which_cameras_were_used(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from sop_video_agent.zones import load_cameras

    cams = Path(__file__).parent.parent / "config" / "cameras.yaml"
    cfg = run_cli(monkeypatch, tmp_path, "--zones", "z1", "--cameras", str(cams)).configs[0]
    assert (cfg.zones, cfg.cameras) == ("z1", load_cameras(cams).digest)
    assert run_cli(monkeypatch, tmp_path, "--overwrite").configs[0].cameras == ""
    with pytest.raises(SystemExit, match="drop --agent"):
        run_cli(monkeypatch, tmp_path, "--zones", "z1", "--agent", "a3", "--overwrite")


def test_clip_option_runs_only_the_named_clips(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from sop_video_agent.behaviours import write_manifest

    clips = [ClipLabel(f"c{i}", f"c{i}.mp4", "train", "Safe", "R4", False) for i in range(4)]
    write_manifest(clips, tmp_path / "manifest.jsonl")
    picked = run_cli(monkeypatch, tmp_path, "--split", "train", "--clip", "c3", "--clip", "c1")
    assert picked.clips[0] == ["c1", "c3"]
    with pytest.raises(SystemExit, match="c9"):
        run_cli(monkeypatch, tmp_path, "--split", "train", "--clip", "c9")
