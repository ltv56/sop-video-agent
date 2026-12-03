import numpy as np

from sop_video_agent.eval import (
    Prediction,
    bootstrap_ci,
    false_alarm_rate,
    percentile,
    rule_metrics,
)


def pred(clip: str, rule: str, truth: bool, flagged: bool) -> Prediction:
    return Prediction(clip, rule, truth=truth, flagged=flagged, clip_has_violation=truth)


def test_rule_metrics_counts() -> None:
    preds = [
        pred("a", "R1", True, True),
        pred("b", "R1", True, False),
        pred("c", "R1", False, True),
        pred("d", "R1", False, False),
    ]
    m = rule_metrics(preds, "R1")
    assert (m.tp, m.fp, m.fn) == (1, 1, 1)
    assert m.precision == 0.5
    assert m.recall == 0.5
    assert m.f1 == 0.5


def test_metrics_with_no_positives_are_zero_not_error() -> None:
    m = rule_metrics([pred("a", "R1", False, False)], "R1")
    assert (m.precision, m.recall, m.f1) == (0.0, 0.0, 0.0)


def test_false_alarm_rate_over_clean_clips() -> None:
    preds = [
        Prediction("s1", "R1", truth=False, flagged=True, clip_has_violation=False),
        Prediction("s1", "R2", truth=False, flagged=False, clip_has_violation=False),
        Prediction("s2", "R1", truth=False, flagged=False, clip_has_violation=False),
        Prediction("s2", "R2", truth=False, flagged=False, clip_has_violation=False),
        Prediction("u1", "R1", truth=True, flagged=True, clip_has_violation=True),
    ]
    assert false_alarm_rate(preds) == 0.5


def test_percentile() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == 3.0
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 95) == 4.8


def test_bootstrap_ci_is_reproducible_and_brackets_estimate() -> None:
    values = [1.0] * 30 + [0.0] * 70
    lo, hi = bootstrap_ci(values, np.mean, n=1000, seed=0)
    assert (lo, hi) == bootstrap_ci(values, np.mean, n=1000, seed=0)
    assert lo < 0.3 < hi


def test_bootstrap_metric_resamples_clips_not_rows() -> None:
    from sop_video_agent.eval import bootstrap_metric

    preds = [pred(f"c{i}", "R1", True, i % 2 == 0) for i in range(40)]
    lo, hi = bootstrap_metric(preds, lambda ps: rule_metrics(ps, "R1").recall, n=500, seed=1)
    assert lo < 0.5 < hi
    assert 0.0 <= lo <= hi <= 1.0
