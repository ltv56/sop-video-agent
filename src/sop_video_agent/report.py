import json
from collections import Counter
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
from sop_video_agent.truth import TruthTable, score_run


@dataclass(frozen=True)
class Scoring:
    predictions: list[Prediction]
    count: int
    unit: str
    line: str
    resampled: str  # what the bootstrap draws, e.g. "clips" or "recordings"


def score(run: RunResult, truth: TruthTable | None) -> Scoring:
    """Predictions for a run, plus a report line saying which labels scored them."""
    if truth is None:
        line = "- labels: one per clip, as stored in the run file"
        return Scoring(to_predictions(run), len(run.clips), "clips", line, "clips")
    s = score_run(run, truth)
    line = (
        f"- labels: per video, table `{truth.digest()}`: {s.videos} videos scored; "
        f"copies folded {s.folded}, copies from the other split dropped {s.dropped}, "
        f"conflicting rule labels skipped {s.excluded}"
    )
    if s.disagreements:
        line += f"; folded copies answered differently {s.disagreements}"
    resampled = "videos"
    if any(p.group for p in s.predictions):
        resampled = "recordings"
        units = len({p.group or p.clip_id for p in s.predictions})
        line += f"; CIs resample {units} recordings (clips cut from the same footage)"
    return Scoring(s.predictions, s.videos, "videos", line, resampled)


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


def format_ci(lo: float, hi: float, sign: bool = False) -> str:
    return f"[{lo:+.2f}, {hi:+.2f}]" if sign else f"[{lo:.2f}, {hi:.2f}]"


def rule_metric(rid: str, field: str) -> Metric:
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


def _agent_line(run: RunResult) -> list[str]:
    cfg = run.config
    if cfg.agent == "none":
        return []
    steps = [sum(1 for s in c.trace if s.usage.calls) for c in run.clips]
    mean = sum(steps) / len(steps) if steps else 0.0
    stopped = sum(bool(c.stopped) for c in run.clips)
    return [
        f"- agent `{cfg.agent}`: at most {cfg.max_steps} steps per clip, {mean:.1f} on average, "
        f"{stopped} clips stopped at the limit"
    ]


def _recheck_line(run: RunResult) -> list[str]:
    if run.config.recheck == "none":
        return []
    looked = dropped = 0
    for clip in run.clips:
        for res in clip.results:
            try:
                raw = json.loads(res.raw)
            except ValueError:
                continue
            if isinstance(raw, dict) and "recheck" in raw:
                looked += 1
                dropped += not res.verdict.violation
    flags = "flag" if looked == 1 else "flags"
    name = run.config.recheck
    return [f"- recheck `{name}`: {looked} {flags} looked at again, {dropped} dropped"]


def _zones_line(run: RunResult) -> list[str]:
    if run.config.zones == "none":
        return []
    found = Counter(c.camera for c in run.clips if c.camera)
    names = ", ".join(f"{cam} {n}" for cam, n in sorted(found.items()))
    return [
        f"- zones `{run.config.zones}`: camera found for {found.total()} of {len(run.clips)} "
        f"clips ({names}); a rule with a zone in that camera is checked by the person detector"
    ]


def render_trace(run: RunResult, clip_id: str) -> str:
    clip = {c.label.clip_id: c for c in run.clips}[clip_id]
    lines = [f"Clip {clip_id}: {clip.label.label}, {clip.duration_s:.1f} s, run {run.run_id}"]
    if not clip.trace:
        lines.append("No agent trace: this run used the fixed pipeline.")
    for i, step in enumerate(clip.trace, 1):
        said = f": {step.text}" if step.text else ""
        if step.usage.calls:
            lines.append(f"{i}. model ({step.usage.latency_s:.1f} s){said}")
        else:
            lines.append(f"{i}. {step.text}")
        lines += [f"   {t.name}({t.arguments}) -> {t.result}" for t in step.tools]
    if clip.stopped:
        lines.append(f"Stopped: {clip.stopped}")
    flagged = [r.rule_id for r in clip.results if r.verdict.violation]
    lines.append("Reported: " + (", ".join(flagged) or "nothing"))
    return "\n".join(lines) + "\n"


def render_report(run: RunResult, boot_n: int = 1000, truth: TruthTable | None = None) -> str:
    scoring = score(run, truth)
    preds = scoring.predictions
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
        *_agent_line(run),
        *_zones_line(run),
        *_recheck_line(run),
        scoring.line,
        *_provenance(meta, cfg.rules, cfg.clip_set),
        "",
        "| Rule | TP | FP | FN | Precision (95% CI) | Recall (95% CI) | F1 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rid in rule_ids:
        m = rule_metrics(preds, rid)
        p_ci = bootstrap_metric(preds, rule_metric(rid, "precision"), boot_n, seed)
        r_ci = bootstrap_metric(preds, rule_metric(rid, "recall"), boot_n, seed)
        lines.append(
            f"| {rid} | {m.tp} | {m.fp} | {m.fn} | {m.precision:.2f} {format_ci(*p_ci)} "
            f"| {m.recall:.2f} {format_ci(*r_ci)} | {m.f1:.2f} |"
        )

    far = false_alarm_rate(preds)
    far_ci = bootstrap_metric(preds, false_alarm_rate, boot_n, seed)
    n_clean = len({p.clip_id for p in preds if not p.clip_has_violation})
    lines += [
        "",
        f"False-alarm rate on clean {scoring.unit}: {far:.2f} {format_ci(*far_ci)} (N={n_clean})",
    ]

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


@dataclass(frozen=True)
class MetricChange:
    name: str
    a: float
    b: float
    diff: float
    lo: float
    hi: float
    change: str
    higher_is_better: bool

    def describe(self) -> str:
        return f"{self.name} ({self.diff:+.2f} {format_ci(self.lo, self.hi, sign=True)})"


def compare_metrics(
    a: RunResult, b: RunResult, boot_n: int = 1000, truth: TruthTable | None = None
) -> list[MetricChange]:
    if {c.label.clip_id for c in a.clips} != {c.label.clip_id for c in b.clips}:
        raise ValueError("paired comparison needs two runs over the same clips")
    pa, pb = score(a, truth).predictions, score(b, truth).predictions
    rows: list[tuple[str, Metric, bool]] = []
    for rid in sorted({p.rule_id for p in [*pa, *pb]}):
        for name in ("precision", "recall", "F1"):
            rows.append((f"{rid} {name}", rule_metric(rid, name.lower()), True))
    rows.append(("false-alarm rate", false_alarm_rate, False))
    out = []
    for name, fn, higher in rows:
        diff, lo, hi = paired_bootstrap(pa, pb, fn, boot_n, a.config.seed)
        out.append(
            MetricChange(name, fn(pa), fn(pb), diff, lo, hi, verdict(lo, hi, higher), higher)
        )
    return out


# compare_metrics already requires both runs to cover the same clips.
CLIP_SELECTION = {"per_label", "clip_set"}


def changed_settings(a: RunResult, b: RunResult) -> list[str]:
    ca, cb = asdict(a.config), asdict(b.config)
    return [
        f"{k} {ca[k]} → {cb[k]}"
        for k in sorted(ca)
        if k not in CLIP_SELECTION and ca[k] != cb[k] and "" not in (ca[k], cb[k])
    ]


def unrecorded_settings(a: RunResult, b: RunResult) -> list[str]:
    ca, cb = asdict(a.config), asdict(b.config)
    return [k for k in sorted(ca) if (ca[k] == "") != (cb[k] == "")]


def render_comparison(
    a: RunResult, b: RunResult, boot_n: int = 1000, truth: TruthTable | None = None
) -> str:
    changed = changed_settings(a, b)
    scoring = score(a, truth)
    lines = [
        f"# Compare {a.run_id} → {b.run_id}",
        "",
        f"- {scoring.unit}: {scoring.count}, paired bootstrap over {scoring.resampled} "
        f"({boot_n} resamples, seed {a.config.seed})",
        scoring.line,
        "- changed: " + ("; ".join(changed) if changed else "nothing"),
        *(
            [f"- not recorded in one run: {', '.join(unrecorded_settings(a, b))}"]
            if unrecorded_settings(a, b)
            else []
        ),
        "",
        "| Metric | A | B | B − A (95% CI) | Change |",
        "| --- | --- | --- | --- | --- |",
    ]
    for m in compare_metrics(a, b, boot_n, truth):
        ci = format_ci(m.lo, m.hi, sign=True)
        lines.append(f"| {m.name} | {m.a:.2f} | {m.b:.2f} | {m.diff:+.2f} {ci} | {m.change} |")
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
