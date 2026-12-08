import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from sop_video_agent.behaviours import ClipLabel
from sop_video_agent.cache import CachedVLM, VLMCache
from sop_video_agent.ingest import Frame, sample_frames
from sop_video_agent.pipeline import RunConfig, RunResult, digest, run_pipeline, to_predictions
from sop_video_agent.report import render_report
from sop_video_agent.rules import Rule
from sop_video_agent.vlm import VLMResponse

RULES = [
    Rule(id="R1", title="walkway", question="walkway?", labels=["Safe Walkway Violation"]),
    Rule(
        id="R4", title="overload", question="overload?", labels=["Carrying Overload with Forklift"]
    ),
]


class RuleAwareVLM:
    model = "fake"
    params: dict[str, object] = {}

    def __init__(self) -> None:
        self.calls = 0

    def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
        self.calls += 1
        flagged = "overload?" in prompt
        verdict = json.dumps({"violation": flagged, "start_s": 1, "end_s": 2, "explanation": "x"})
        return VLMResponse(verdict, 50, 5, 0.1 * self.calls)


def labels(video: Path) -> list[ClipLabel]:
    name = video.name
    return [
        ClipLabel("u", name, "test", "Carrying Overload with Forklift", "R4", True),
        ClipLabel("s", name, "test", "Safe Carrying", "R4", False),
    ]


def test_predictions_follow_labels_and_flags(sample_video: Path) -> None:
    config = RunConfig(model="fake", fps=1.0, max_frames=3, split="test")
    run = run_pipeline(labels(sample_video), RULES, RuleAwareVLM(), sample_video.parent, config)
    preds = to_predictions(run)
    assert len(preds) == 4
    by = {(p.clip_id, p.rule_id): p for p in preds}
    assert by[("u", "R4")].truth and by[("u", "R4")].flagged
    assert not by[("u", "R1")].truth
    assert not by[("s", "R4")].truth and by[("s", "R4")].flagged


def test_replay_reproduces_the_same_report(sample_video: Path, tmp_path: Path) -> None:
    config = RunConfig(model="fake", fps=1.0, max_frames=3, split="test")
    cache_path = tmp_path / "c.sqlite"
    first_vlm = CachedVLM(RuleAwareVLM(), VLMCache(cache_path), mode="record")
    first = render_report(
        run_pipeline(labels(sample_video), RULES, first_vlm, sample_video.parent, config)
    )

    inner = RuleAwareVLM()
    replay_vlm = CachedVLM(inner, VLMCache(cache_path), mode="replay")
    second = render_report(
        run_pipeline(labels(sample_video), RULES, replay_vlm, sample_video.parent, config)
    )
    assert inner.calls == 0
    assert first == second
    assert "| R4 |" in first


def test_run_id_changes_with_frame_strategy() -> None:
    a = RunConfig(model="m", fps=1.0, max_frames=8, split="train")
    b = RunConfig(model="m", fps=1.0, max_frames=8, split="train", frame_strategy="first")
    assert a.digest() != b.digest()


def test_old_run_files_load_as_first_frames(tmp_path: Path) -> None:
    from dataclasses import asdict

    from sop_video_agent.pipeline import RunResult, load_run, save_run

    path = tmp_path / "run.json"
    save_run(RunResult("x", RunConfig(model="m", fps=1.0, max_frames=8, split="test"), []), path)
    import json

    data = json.loads(path.read_text())
    del data["config"]["frame_strategy"]
    path.write_text(json.dumps(data))
    assert load_run(path).config.frame_strategy == "first"
    assert "frame_strategy" in asdict(load_run(path).config)


def test_parallel_run_matches_sequential_and_keeps_order(sample_video: Path) -> None:
    cfg1 = RunConfig(model="fake", fps=1.0, max_frames=3, split="test", workers=1)
    cfg4 = RunConfig(model="fake", fps=1.0, max_frames=3, split="test", workers=4)
    many = [
        ClipLabel(f"c{i}", sample_video.name, "test", "Safe Carrying", "R4", False)
        for i in range(8)
    ]
    seq = run_pipeline(many, RULES, RuleAwareVLM(), sample_video.parent, cfg1)
    par = run_pipeline(many, RULES, RuleAwareVLM(), sample_video.parent, cfg4)
    assert [c.label.clip_id for c in par.clips] == [f"c{i}" for i in range(8)]
    assert [[r.verdict for r in c.results] for c in seq.clips] == [
        [r.verdict for r in c.results] for c in par.clips
    ]


def test_cache_is_safe_under_threads(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    cache = VLMCache(tmp_path / "c.sqlite")
    vlm = CachedVLM(RuleAwareVLM(), cache, mode="record")
    img = np.zeros((4, 4, 3), np.uint8)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: vlm.ask([img], f"q{i}"), range(40)))
    assert CachedVLM(RuleAwareVLM(), VLMCache(tmp_path / "c.sqlite"), mode="replay").ask(
        [img], "q39"
    )


def test_ask_all_uses_one_call_per_clip(sample_video: Path) -> None:
    class AllVLM(RuleAwareVLM):
        def ask(self, images: list[np.ndarray], prompt: str) -> VLMResponse:
            self.calls += 1
            body = json.dumps(
                {r.id: {"violation": r.id == "R4", "explanation": "x"} for r in RULES}
            )
            return VLMResponse(body, 80, 8, 2.0)

    vlm = AllVLM()
    config = RunConfig(model="fake", fps=1.0, max_frames=3, split="test", ask="all")
    run = run_pipeline(labels(sample_video), RULES, vlm, sample_video.parent, config)
    assert vlm.calls == 2
    by = {(p.clip_id, p.rule_id): p for p in to_predictions(run)}
    assert by[("u", "R4")].flagged and not by[("u", "R1")].flagged
    report = render_report(run, boot_n=50)
    assert "ask all" in report and "max side 640" in report


def test_each_clip_is_decoded_once(sample_video: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decoded: list[Path] = []

    def counting(path: Path, fps: float) -> list[Frame]:
        decoded.append(path)
        return sample_frames(path, fps)

    monkeypatch.setattr("sop_video_agent.check.sample_frames", counting)
    config = RunConfig(model="fake", fps=1.0, max_frames=3, split="test")
    run_pipeline(labels(sample_video), RULES, RuleAwareVLM(), sample_video.parent, config)
    assert len(decoded) == 2


LEGACY_CONFIGS = {
    "17b0004b34d4": {
        "model": "Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
        "fps": 1.0,
        "max_frames": 8,
        "split": "train",
        "prompt_version": "v1",
        "frame_strategy": "even",
        "seed": 0,
        "price_in_per_m": 0.0,
        "price_out_per_m": 0.0,
    },
    "84509144ef7d": {
        "model": "Qwen/Qwen2.5-VL-7B-Instruct-AWQ",
        "fps": 1.0,
        "max_frames": 8,
        "split": "test",
        "prompt_version": "v1",
        "seed": 0,
        "price_in_per_m": 0.0,
        "price_out_per_m": 0.0,
    },
}


@pytest.mark.parametrize("run_id", sorted(LEGACY_CONFIGS))
def test_older_run_files_keep_their_id(run_id: str, tmp_path: Path) -> None:
    from sop_video_agent.pipeline import load_run

    path = tmp_path / f"{run_id}.json"
    path.write_text(json.dumps({"config": LEGACY_CONFIGS[run_id], "clips": []}))
    assert load_run(path).run_id == run_id


def test_run_id_survives_a_save_and_load(tmp_path: Path) -> None:
    from sop_video_agent.pipeline import RunResult, load_run, save_run

    config = RunConfig(model="m", fps=1.0, max_frames=8, split="test")
    path = tmp_path / "run.json"
    save_run(RunResult("abc123", config, []), path)
    assert load_run(path).run_id == "abc123"
    assert json.loads(path.read_text())["schema"] == 2


def test_run_id_covers_the_rules_and_the_clips(sample_video: Path) -> None:
    config = RunConfig(model="fake", fps=1.0, max_frames=3, split="test")
    clips = labels(sample_video)
    base = run_pipeline(clips, RULES, RuleAwareVLM(), sample_video.parent, config)
    fewer = run_pipeline(clips[:1], RULES, RuleAwareVLM(), sample_video.parent, config)
    changed = [RULES[0].model_copy(update={"question": "other?"}), RULES[1]]
    edited = run_pipeline(clips, changed, RuleAwareVLM(), sample_video.parent, config)
    assert len({base.run_id, fewer.run_id, edited.run_id}) == 3
    assert base.config.clip_set != fewer.config.clip_set
    assert base.config.rules != edited.config.rules


def test_cached_vlm_counts_model_calls_and_cache_hits(tmp_path: Path) -> None:
    img = np.zeros((4, 4, 3), np.uint8)
    vlm = CachedVLM(RuleAwareVLM(), VLMCache(tmp_path / "c.sqlite"), mode="record")
    for prompt in ["a", "a", "b"]:
        vlm.ask([img], prompt)
    assert (vlm.model_calls, vlm.cache_hits) == (2, 1)


def test_report_says_where_answers_came_from(sample_video: Path) -> None:
    from dataclasses import replace

    from sop_video_agent.pipeline import RunMeta

    config = RunConfig(model="fake", fps=1.0, max_frames=3, split="test", workers=2)
    run = run_pipeline(labels(sample_video), RULES, RuleAwareVLM(), sample_video.parent, config)
    live = RunMeta(mode="record", model_calls=4, wall_s=2.5, code_version="abc1234")
    fresh = render_report(replace(run, meta=live), boot_n=20)
    assert "answers: 4 from the model, 0 from the cache (mode record)" in fresh
    assert "Throughput: 4.00 s of video per second" in fresh
    assert "abc1234" in fresh

    replayed = render_report(replace(run, meta=RunMeta(mode="replay", cache_hits=4)), boot_n=20)
    assert "answers: 0 from the model, 4 from the cache (mode replay)" in replayed
    assert "Throughput" not in replayed


def test_comparison_lists_changed_settings_and_verdicts(sample_video: Path) -> None:
    from sop_video_agent.report import render_comparison

    clips = labels(sample_video)
    a_cfg = RunConfig(model="fake", fps=1.0, max_frames=3, split="test")
    b_cfg = RunConfig(model="fake", fps=1.0, max_frames=3, split="test", max_side=1024)
    a = run_pipeline(clips, RULES, RuleAwareVLM(), sample_video.parent, a_cfg)
    b = run_pipeline(clips, RULES, RuleAwareVLM(), sample_video.parent, b_cfg)
    text = render_comparison(a, b, boot_n=50)
    assert f"{a.run_id} → {b.run_id}" in text
    assert "max_side 640 → 1024" in text
    assert "| R4 F1 |" in text and "no clear difference" in text


def recorded_run(video: Path, cache: Path) -> RunResult:
    config = RunConfig(model="fake", fps=1.0, max_frames=3, split="test")
    vlm = CachedVLM(RuleAwareVLM(), VLMCache(cache), mode="record")
    return run_pipeline(labels(video), RULES, vlm, video.parent, config)


def replayer(cache: Path) -> CachedVLM:
    return CachedVLM(RuleAwareVLM(), VLMCache(cache), mode="replay")


def test_verify_reproduces_a_recorded_run(sample_video: Path, tmp_path: Path) -> None:
    from sop_video_agent.pipeline import verify_run

    run = recorded_run(sample_video, tmp_path / "c.sqlite")
    assert verify_run(run, RULES, replayer(tmp_path / "c.sqlite"), sample_video.parent) == []


def test_verify_lists_answers_that_differ(sample_video: Path, tmp_path: Path) -> None:
    from dataclasses import replace

    from sop_video_agent.pipeline import verify_run

    run = recorded_run(sample_video, tmp_path / "c.sqlite")
    first = run.clips[0]
    edited = replace(first, results=[replace(first.results[0], raw="edited"), *first.results[1:]])
    run = replace(run, clips=[edited, *run.clips[1:]])
    problems = verify_run(run, RULES, replayer(tmp_path / "c.sqlite"), sample_video.parent)
    assert problems == ["u R1: answer differs"]


def test_verify_refuses_edited_rules(sample_video: Path, tmp_path: Path) -> None:
    from sop_video_agent.pipeline import verify_run

    run = recorded_run(sample_video, tmp_path / "c.sqlite")
    edited = [RULES[0].model_copy(update={"question": "other?"}), RULES[1]]
    with pytest.raises(ValueError, match="rules changed"):
        verify_run(run, edited, replayer(tmp_path / "c.sqlite"), sample_video.parent)


def test_changed_settings_skip_clip_selection_and_unrecorded_fields(sample_video: Path) -> None:
    from dataclasses import replace

    from sop_video_agent.report import changed_settings, unrecorded_settings

    config = RunConfig(model="fake", fps=1.0, max_frames=3, split="test", per_label=20)
    new = run_pipeline(labels(sample_video), RULES, RuleAwareVLM(), sample_video.parent, config)
    old_config = replace(new.config, per_label=0, rules="", clip_set="", max_side=1024)
    old = replace(new, run_id="old", config=old_config)
    assert changed_settings(old, new) == ["max_side 1024 → 640"]
    assert unrecorded_settings(old, new) == ["clip_set", "rules"]


def test_run_id_changes_with_sampling_params() -> None:
    base = RunConfig(model="m", fps=1.0, max_frames=8, split="train")
    assert base.digest() != RunConfig(**{**asdict(base), "max_tokens": 1024}).digest()
    assert base.digest() != RunConfig(**{**asdict(base), "temperature": 0.7}).digest()


def test_default_sampling_params_keep_published_run_ids() -> None:
    cfg = RunConfig(model="m", fps=1.0, max_frames=8, split="train")
    data = asdict(cfg)
    for key in ("agent", "max_steps", "recheck", "zones", "cameras", "max_tokens", "temperature"):
        del data[key]
    assert cfg.digest() == digest(data)
