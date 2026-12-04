from collections.abc import Callable, Sequence

from sop_video_agent.eval import (
    Prediction,
    bootstrap_metric,
    false_alarm_rate,
    percentile,
    rule_metrics,
)
from sop_video_agent.pipeline import RunMeta, RunResult, to_predictions


def _ci(lo: float, hi: float) -> str:
    return f"[{lo:.2f}, {hi:.2f}]"


def _metric(rid: str, field: str) -> Callable[[Sequence[Prediction]], float]:
    def fn(ps: Sequence[Prediction]) -> float:
        return float(getattr(rule_metrics(ps, rid), field))

    return fn


def _provenance(meta: RunMeta, rules: str, clip_set: str) -> list[str]:
    lines = []
    if meta.mode:
        lines.append(
            f"- answers: {meta.model_calls} from the model, {meta.cache_hits} from the cache "
            f"(mode {meta.mode})"
        )
    made = [f"code `{meta.code_version}`"] if meta.code_version else []
    made += [f"started {meta.started_at}"] if meta.started_at else []
    made += [f"rules `{rules}`"] if rules else []
    made += [f"clip set `{clip_set}`"] if clip_set else []
    if made:
        lines.append("- " + ", ".join(made))
    return lines


def render_report(run: RunResult, boot_n: int = 1000) -> str:
    preds = to_predictions(run)
    cfg = run.config
    meta = run.meta
    rule_ids = sorted({p.rule_id for p in preds})
    seed = cfg.seed
    subset = f"at most {cfg.per_label} per class, " if cfg.per_label else ""

    lines = [
        f"# Run {run.run_id}",
        "",
        f"- model: `{cfg.model}`, prompt `{cfg.prompt_version}`, ask {cfg.ask}",
        f"- frames: up to {cfg.max_frames} ({cfg.frame_strategy}) at {cfg.fps} fps, "
        f"max side {cfg.max_side} px",
        f"- clips: {len(run.clips)} from split `{cfg.split}` ({subset}seed {seed}), "
        f"{cfg.workers} in parallel",
        *_provenance(meta, cfg.rules, cfg.clip_set),
        "",
        "| Rule | TP | FP | FN | Precision (95% CI) | Recall (95% CI) | F1 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rid in rule_ids:
        m = rule_metrics(preds, rid)
        p_ci = bootstrap_metric(preds, _metric(rid, "precision"), boot_n, seed)
        r_ci = bootstrap_metric(preds, _metric(rid, "recall"), boot_n, seed)
        lines.append(
            f"| {rid} | {m.tp} | {m.fp} | {m.fn} | {m.precision:.2f} {_ci(*p_ci)} "
            f"| {m.recall:.2f} {_ci(*r_ci)} | {m.f1:.2f} |"
        )

    far = false_alarm_rate(preds)
    far_ci = bootstrap_metric(preds, false_alarm_rate, boot_n, seed)
    n_clean = sum(not c.label.violation for c in run.clips)
    lines += ["", f"False-alarm rate on clean clips: {far:.2f} {_ci(*far_ci)} (N={n_clean})"]

    clip_latency = [sum(r.usage.latency_s for r in c.results) for c in run.clips]
    calls = sum(r.usage.calls for c in run.clips for r in c.results)
    tokens_in = sum(r.usage.prompt_tokens for c in run.clips for r in c.results)
    tokens_out = sum(r.usage.completion_tokens for c in run.clips for r in c.results)
    video_s = sum(c.duration_s for c in run.clips)
    hours = video_s / 3600
    parse_errors = sum(r.verdict.parse_error for c in run.clips for r in c.results)
    lines += [
        "",
        f"Latency per clip: p50 {percentile(clip_latency, 50):.2f}s, "
        f"p95 {percentile(clip_latency, 95):.2f}s",
    ]
    if meta.mode and meta.cache_hits == 0 and meta.wall_s > 0:
        lines.append(
            f"Throughput: {video_s / meta.wall_s:.2f} s of video per second "
            f"({meta.wall_s / 60:.1f} min wall clock)"
        )
    lines += [
        f"Model calls per video-hour: {calls / hours:.0f}; "
        f"tokens per video-hour: {(tokens_in + tokens_out) / hours:.0f}",
        f"Unparseable verdicts: {parse_errors} of {sum(len(c.results) for c in run.clips)}",
    ]
    cost = (tokens_in * cfg.price_in_per_m + tokens_out * cfg.price_out_per_m) / 1e6
    if cfg.price_in_per_m or cfg.price_out_per_m:
        lines.append(f"Cost per video-hour: ${cost / hours:.2f} (reference prices)")
    else:
        lines.append("Cost per video-hour: n/a (no reference price set)")
    return "\n".join(lines) + "\n"
