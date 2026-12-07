import os
from pathlib import Path

import yaml
from pydantic import BaseModel, StrictStr

from sop_video_agent.cache import open_cache
from sop_video_agent.eval import bootstrap_metric, false_alarm_rate, rule_metrics
from sop_video_agent.pipeline import RunConfig, RunResult, load_run
from sop_video_agent.report import (
    changed_settings,
    compare_metrics,
    format_ci,
    render_comparison,
    render_report,
    rule_metric,
    score,
    summarize_usage,
)
from sop_video_agent.truth import TruthTable, load_truth

BEGIN = "<!-- results:begin -->"
END = "<!-- results:end -->"
# The dataset's train split is this project's dev split.
SPLIT_ROLE = {"train": "dev", "test": "test"}


class Benchmark(BaseModel):
    labels: StrictStr | None = None
    runs: list[StrictStr]
    comparisons: list[tuple[StrictStr, StrictStr]] = []


def load_benchmark(path: Path) -> Benchmark:
    return Benchmark(**yaml.safe_load(path.read_text(encoding="utf-8")))


def method(cfg: RunConfig) -> str:
    if cfg.agent != "none":
        return f"agent `{cfg.agent}`"
    parts = ["pipeline"]
    if cfg.zones != "none":
        parts.append(f"zones `{cfg.zones}`")
    if cfg.recheck != "none":
        parts.append(f"recheck `{cfg.recheck}`")
    return " + ".join(parts)


def _run_row(
    run: RunResult, link: str, rule_ids: list[str], boot_n: int, truth: TruthTable | None
) -> str:
    cfg = run.config
    scoring = score(run, truth)
    preds = scoring.predictions
    use = summarize_usage(run)
    cells = [
        f"[{run.run_id}]({link}/{run.run_id}.md)",
        method(cfg),
        f"`{cfg.prompt_version}`",
        f"{cfg.max_side} px",
        f"{scoring.count} {SPLIT_ROLE.get(cfg.split, cfg.split)} {scoring.unit}",
    ]
    for rid in rule_ids:
        lo, hi = bootstrap_metric(preds, rule_metric(rid, "f1"), boot_n, cfg.seed)
        cells.append(f"{rule_metrics(preds, rid).f1:.2f} {format_ci(lo, hi)}")
    far_lo, far_hi = bootstrap_metric(preds, false_alarm_rate, boot_n, cfg.seed)
    parallel = f" ({cfg.workers} parallel)" if cfg.workers > 1 else ""
    cells += [
        f"{false_alarm_rate(preds):.2f} {format_ci(far_lo, far_hi)}",
        f"{use.p50_s:.1f} s{parallel}",
        f"{use.tokens_per_hour / 1e6:.1f} M",
    ]
    return "| " + " | ".join(cells) + " |"


def _comparison_line(
    a: RunResult, b: RunResult, link: str, boot_n: int, truth: TruthTable | None
) -> str:
    shown = [
        m
        for m in compare_metrics(a, b, boot_n, truth)
        if m.name.endswith("F1") or "false" in m.name
    ]

    def names(change: str) -> str:
        picked = [m for m in shown if m.change == change]
        found = [m.name if change == "no clear difference" else m.describe() for m in picked]
        return ", ".join(found) or "none"

    changed = "; ".join(changed_settings(a, b)) or "nothing"
    return (
        f"- [{a.run_id} → {b.run_id}]({link}/compare-{a.run_id}-{b.run_id}.md), "
        f"changed {changed}. Better: {names('better')}. Worse: {names('worse')}. "
        f"No clear difference: {names('no clear difference')}."
    )


def _labels_note(truth: TruthTable | None, labels_link: str) -> str:
    if truth is None:
        return "Labels: one per clip, as the dataset files them."
    videos = truth.videos
    clips = sum(len(v.clips) for v in videos)
    copies = sum(len(v.clips) > 1 for v in videos)
    conflicts = sum(bool(v.conflicts) for v in videos)
    return (
        f"Labels: per video from [{labels_link}]({labels_link}) `{truth.digest()}`: "
        f"{clips} clips are {len(videos)} distinct videos. {copies} videos were filed more "
        f"than once; each is scored once with the labels of all copies joined. {conflicts} "
        "have one rule labelled both safe and unsafe; that rule is not scored for them. "
        "Test clips that share footage with train, as copies or as cuts of the same "
        "recording, are left out of test scores."
    )


def render_summary(
    runs: list[RunResult],
    pairs: list[tuple[RunResult, RunResult]],
    link: str,
    boot_n: int,
    truth: TruthTable | None = None,
    labels_link: str = "",
) -> str:
    rule_ids = sorted({r.rule_id for run in runs for c in run.clips for r in c.results})
    models = sorted({f"`{run.config.model}`" for run in runs})
    unit = "videos" if truth else "clips"
    head = [
        "Run",
        "Method",
        "Prompt",
        "Image",
        unit.capitalize(),
        *(f"{rid} F1" for rid in rule_ids),
    ]
    head += ["False alarms", "Latency p50", "Tokens / video-hour"]
    over = unit
    if truth and any(v.recording for v in truth.videos):
        over = "recordings: clips cut from the same footage are drawn together"
    lines = [
        f"Model: {', '.join(models)}. Each cell has a 95% bootstrap CI over {over}. "
        f"False alarms is the share of clean {unit} with at least one flag.",
        "",
        _labels_note(truth, labels_link),
        "",
        "| " + " | ".join(head) + " |",
        "|" + " --- |" * len(head),
        *(_run_row(run, link, rule_ids, boot_n, truth) for run in runs),
    ]
    if pairs:
        lines += [
            "",
            "Paired comparisons. A change counts as better or worse only when the 95% CI "
            "of the difference excludes 0.",
            "",
            *(_comparison_line(a, b, link, boot_n, truth) for a, b in pairs),
        ]
    return "\n".join(lines) + "\n"


def _replace_section(text: str, section: str, readme: Path) -> str:
    start, end = text.find(BEGIN), text.find(END)
    if start == -1 or end < start:
        raise ValueError(f"{readme} needs {BEGIN} and {END}")
    return text[: start + len(BEGIN)] + "\n" + section + text[end:]


def publish(results_dir: Path, readme: Path, boot_n: int = 1000) -> None:
    """Render reports, comparisons and the README table from the runs in benchmark.yaml."""
    bench = load_benchmark(results_dir / "benchmark.yaml")
    runs: dict[str, RunResult] = {}
    for rid in bench.runs:
        run = load_run(results_dir / f"{rid}.json")
        if run.run_id != rid:
            raise ValueError(f"{rid}.json holds run {run.run_id}")
        runs[rid] = run
    missing = {rid for pair in bench.comparisons for rid in pair} - runs.keys()
    if missing:
        raise ValueError(f"comparisons name runs not listed in runs: {sorted(missing)}")
    # A published number must be checkable: each run ships the answers it replays from.
    for rid in runs:
        tape = results_dir / "cassettes" / f"{rid}.jsonl"
        if not tape.exists():
            raise ValueError(f"no cassette for {rid}; write {tape} with sva verify --cassette")
        open_cache(tape)
    labels_path = results_dir / bench.labels if bench.labels else None
    truth = load_truth(labels_path) if labels_path else None

    written = set()
    for rid, run in runs.items():
        text = render_report(run, boot_n, truth)
        (results_dir / f"{rid}.md").write_text(text, encoding="utf-8")
        written.add(f"{rid}.md")
    for a, b in bench.comparisons:
        name = f"compare-{a}-{b}.md"
        text = render_comparison(runs[a], runs[b], boot_n, truth)
        (results_dir / name).write_text(text, encoding="utf-8")
        written.add(name)
    for stale in results_dir.glob("*.md"):
        if stale.name not in written:
            stale.unlink()

    def rel(path: Path) -> str:
        return Path(os.path.relpath(path, readme.parent)).as_posix()

    pairs = [(runs[a], runs[b]) for a, b in bench.comparisons]
    labels_link = rel(labels_path) if labels_path else ""
    section = render_summary(
        list(runs.values()), pairs, rel(results_dir), boot_n, truth, labels_link
    )
    text = readme.read_text(encoding="utf-8")
    readme.write_text(_replace_section(text, section, readme), encoding="utf-8")
