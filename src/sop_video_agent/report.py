from collections.abc import Sequence
from dataclasses import asdict, dataclass

from sop_video_agent.eval import (
    Metric,
    Prediction,
    bootstrap_metric,
    false_alarm_rate,
    paired_bootstrap,
    percentile,
    rule_metrics,
    verdict,
)
from sop_video_agent.pipeline import RunMeta, RunResult, to_predictions


@dataclass(frozen=True)
class UsageSummary:
    p50_s: float
    p95_s: float
    calls_per_hour: float
    tokens_in: int
    tokens_out: int
    video_s: float

    @property
    def hours(self) -> float:
        return self.video_s / 3600

    @property
    def tokens_per_hour(self) -> float:
        return (self.tokens_in + self.tokens_out) / self.hours


def summarize_usage(run: RunResult) -> UsageSummary:
    usages = [r.usage for c in run.clips for r in c.results]
    clip_latency = [sum(r.usage.latency_s for r in c.results) for c in run.clips]
    video_s = sum(c.duration_s for c in run.clips)
    return UsageSummary(
        p50_s=percentile(clip_latency, 50),
        p95_s=percentile(clip_latency, 95),
        calls_per_hour=sum(u.calls for u in usages) / (video_s / 3600),
        tokens_in=sum(u.prompt_tokens for u in usages),
        tokens_out=sum(u.completion_tokens for u in usages),
        video_s=video_s,
    )


def _ci(lo: float, hi: float, sign: bool = False) -> str:
    return f"[{lo:+.2f}, {hi:+.2f}]" if sign else f"[{lo:.2f}, {hi:.2f}]"


def _metric(rid: str, field: str) -> Metric:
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

    use = summarize_usage(run)
    parse_errors = sum(r.verdict.parse_error for c in run.clips for r in c.results)
    lines += ["", f"Latency per clip: p50 {use.p50_s:.2f}s, p95 {use.p95_s:.2f}s"]
    if meta.mode and meta.cache_hits == 0 and meta.wall_s > 0:
        lines.append(
            f"Throughput: {use.video_s / meta.wall_s:.2f} s of video per second "
            f"({meta.wall_s / 60:.1f} min wall clock)"
        )
    lines += [
        f"Model calls per video-hour: {use.calls_per_hour:.0f}; "
        f"tokens per video-hour: {use.tokens_per_hour:.0f}",
        f"Unparseable verdicts: {parse_errors} of {sum(len(c.results) for c in run.clips)}",
    ]
    cost = (use.tokens_in * cfg.price_in_per_m + use.tokens_out * cfg.price_out_per_m) / 1e6
    if cfg.price_in_per_m or cfg.price_out_per_m:
        lines.append(f"Cost per video-hour: ${cost / use.hours:.2f} (reference prices)")
    else:
        lines.append("Cost per video-hour: n/a (no reference price set)")
    return "\n".join(lines) + "\n"


def render_comparison(a: RunResult, b: RunResult, boot_n: int = 1000) -> str:
    if {c.label.clip_id for c in a.clips} != {c.label.clip_id for c in b.clips}:
        raise ValueError("paired comparison needs two runs over the same clips")
    pa, pb = to_predictions(a), to_predictions(b)
    seed = a.config.seed
    ca, cb = asdict(a.config), asdict(b.config)
    changed = [f"{k}: {ca.get(k)} → {cb.get(k)}" for k in sorted(ca) if ca.get(k) != cb.get(k)]
    lines = [
        f"# Compare {a.run_id} → {b.run_id}",
        "",
        f"- clips: {len(a.clips)}, paired bootstrap over clips ({boot_n} resamples, seed {seed})",
        "- changed: " + ("; ".join(changed) if changed else "nothing"),
        "",
        "| Metric | A | B | B − A (95% CI) | Change |",
        "| --- | --- | --- | --- | --- |",
    ]
    rows: list[tuple[str, Metric, bool]] = []
    for rid in sorted({p.rule_id for p in [*pa, *pb]}):
        for name in ("precision", "recall", "F1"):
            rows.append((f"{rid} {name}", _metric(rid, name.lower()), True))
    rows.append(("False-alarm rate", false_alarm_rate, False))
    for name, fn, higher in rows:
        diff, lo, hi = paired_bootstrap(pa, pb, fn, boot_n, seed)
        lines.append(
            f"| {name} | {fn(pa):.2f} | {fn(pb):.2f} | {diff:+.2f} {_ci(lo, hi, sign=True)} "
            f"| {verdict(lo, hi, higher)} |"
        )
    ua, ub = summarize_usage(a), summarize_usage(b)
    lines += [
        "",
        f"Latency per clip, p50: {ua.p50_s:.2f}s → {ub.p50_s:.2f}s "
        f"({a.config.workers} → {b.config.workers} clips in parallel)",
        f"Tokens per video-hour: {ua.tokens_per_hour:.0f} → {ub.tokens_per_hour:.0f}",
        "",
        "Change is better or worse only when the 95% CI of B − A excludes 0.",
    ]
    return "\n".join(lines) + "\n"
