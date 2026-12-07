from collections.abc import Sequence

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


def test_clips_of_one_group_are_resampled_together() -> None:
    from dataclasses import replace

    from sop_video_agent.eval import bootstrap_metric, paired_bootstrap

    preds = [pred(f"c{i}", "R1", True, True) for i in range(10)]
    grouped = [replace(p, group="g") if p.clip_id in ("c0", "c1") else p for p in preds]

    def c0_minus_c1(ps: Sequence[Prediction]) -> float:
        return float(sum(p.clip_id == "c0" for p in ps) - sum(p.clip_id == "c1" for p in ps))

    assert bootstrap_metric(grouped, c0_minus_c1, n=200, seed=0) == (0.0, 0.0)
    assert bootstrap_metric(preds, c0_minus_c1, n=200, seed=0) != (0.0, 0.0)
    assert paired_bootstrap(grouped, grouped, c0_minus_c1, n=200, seed=0) == (0.0, 0.0, 0.0)


def test_paired_difference_of_identical_runs_is_zero() -> None:
    from sop_video_agent.eval import paired_bootstrap

    preds = [pred(f"c{i}", "R1", i % 2 == 0, i % 3 == 0) for i in range(30)]
    recall = lambda ps: rule_metrics(ps, "R1").recall  # noqa: E731
    assert paired_bootstrap(preds, preds, recall, n=200) == (0.0, 0.0, 0.0)


def test_paired_difference_detects_a_consistent_gain() -> None:
    from sop_video_agent.eval import paired_bootstrap

    a = [pred(f"c{i}", "R1", True, i < 10) for i in range(40)]
    b = [pred(f"c{i}", "R1", True, i < 30) for i in range(40)]
    diff, lo, hi = paired_bootstrap(a, b, lambda ps: rule_metrics(ps, "R1").recall, n=500)
    assert diff == 0.5
    assert 0 < lo <= diff <= hi


def test_paired_difference_needs_the_same_clips() -> None:
    import pytest

    from sop_video_agent.eval import paired_bootstrap

    with pytest.raises(ValueError, match="same clips"):
        paired_bootstrap([pred("a", "R1", True, True)], [pred("b", "R1", True, True)], len)


def test_verdict_only_claims_a_change_when_the_interval_excludes_zero() -> None:
    from sop_video_agent.eval import verdict

    assert verdict(0.01, 0.2) == "better"
    assert verdict(-0.3, -0.05) == "worse"
    assert verdict(0.0, 0.2) == "no clear difference"
    assert verdict(0.01, 0.2, higher_is_better=False) == "worse"
