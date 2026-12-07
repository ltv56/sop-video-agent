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
    group: str = ""  # clips of one group are resampled together; empty means the clip alone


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


Metric = Callable[[Sequence[Prediction]], float]


def _units(preds: Sequence[Prediction]) -> dict[str, list[Prediction]]:
    """What the bootstrap resamples: groups when set, else clips."""
    out: dict[str, list[Prediction]] = {}
    for p in preds:
        out.setdefault(p.group or p.clip_id, []).append(p)
    return out


def bootstrap_metric(
    preds: Sequence[Prediction],
    metric: Metric,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    units = list(_units(preds).values())
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        sample = [p for i in rng.integers(0, len(units), len(units)) for p in units[i]]
        stats.append(metric(sample))
    return float(np.percentile(stats, 100 * alpha / 2)), float(
        np.percentile(stats, 100 * (1 - alpha / 2))
    )


def paired_bootstrap(
    a: Sequence[Prediction],
    b: Sequence[Prediction],
    metric: Metric,
    n: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """metric(b) - metric(a) with a CI from resampling the same units in both runs."""
    ga, gb = _units(a), _units(b)
    if ga.keys() != gb.keys():
        raise ValueError("paired comparison needs two runs over the same clips")
    ids = sorted(ga)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(ids), len(ids))
        sample_a = [p for i in idx for p in ga[ids[i]]]
        sample_b = [p for i in idx for p in gb[ids[i]]]
        diffs.append(metric(sample_b) - metric(sample_a))
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(metric(b) - metric(a)), float(lo), float(hi)


def verdict(lo: float, hi: float, higher_is_better: bool = True) -> str:
    if lo > 0:
        return "better" if higher_is_better else "worse"
    if hi < 0:
        return "worse" if higher_is_better else "better"
    return "no clear difference"
