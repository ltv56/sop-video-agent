from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Prediction:
    clip_id: str
    rule_id: str
    truth: bool
    flagged: bool
    clip_has_violation: bool


@dataclass(frozen=True)
class RuleMetrics:
    rule_id: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


def _ratio(num: float, den: float) -> float:
    return num / den if den else 0.0


def rule_metrics(preds: Sequence[Prediction], rule_id: str) -> RuleMetrics:
    own = [p for p in preds if p.rule_id == rule_id]
    tp = sum(p.truth and p.flagged for p in own)
    fp = sum(not p.truth and p.flagged for p in own)
    fn = sum(p.truth and not p.flagged for p in own)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return RuleMetrics(
        rule_id, tp, fp, fn, precision, recall, _ratio(2 * precision * recall, precision + recall)
    )


def false_alarm_rate(preds: Sequence[Prediction]) -> float:
    clean: dict[str, bool] = {}
    for p in preds:
        if not p.clip_has_violation:
            clean[p.clip_id] = clean.get(p.clip_id, False) or p.flagged
    return _ratio(sum(clean.values()), len(clean))


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q))


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float],
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    stats = [stat(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(n)]
    return float(np.percentile(stats, 100 * alpha / 2)), float(
        np.percentile(stats, 100 * (1 - alpha / 2))
    )


def bootstrap_metric(
    preds: Sequence[Prediction],
    metric: Callable[[Sequence[Prediction]], float],
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    by_clip: dict[str, list[Prediction]] = {}
    for p in preds:
        by_clip.setdefault(p.clip_id, []).append(p)
    clips = list(by_clip.values())
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        sample = [p for i in rng.integers(0, len(clips), len(clips)) for p in clips[i]]
        stats.append(metric(sample))
    return float(np.percentile(stats, 100 * alpha / 2)), float(
        np.percentile(stats, 100 * (1 - alpha / 2))
    )
