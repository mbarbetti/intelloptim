"""Calculations on trial histories."""

from __future__ import annotations

import math
from typing import List, Optional

import pytest

from intelloptim._internal.schemas import TrialRecord, TrialState
from intelloptim.analysis import (
    ROBUST_QUANTILES,
    completed_values,
    improvement_indices,
    quantile,
    robust_bins,
    rolling_mean,
    running_best,
    summarize,
)


def _rec(
    number: int,
    value: Optional[float],
    state: TrialState = TrialState.COMPLETE,
    duration: Optional[float] = None,
) -> TrialRecord:
    return TrialRecord(
        number=number,
        trial_id=str(number),
        state=state,
        value=value,
        params={"x": float(number)},
        duration_seconds=duration,
    )


def test_running_best_minimize_and_maximize() -> None:
    assert running_best([3.0, 1.0, 2.0], "minimize") == [3.0, 1.0, 1.0]
    assert running_best([3.0, 1.0, 5.0], "maximize") == [3.0, 3.0, 5.0]
    assert running_best([], "minimize") == []


def test_unknown_direction_is_rejected() -> None:
    with pytest.raises(ValueError, match="direction"):
        running_best([1.0], "sideways")


def test_improvements_are_strict() -> None:
    assert improvement_indices([3.0, 3.0, 1.0, 1.0, 0.5], "minimize") == [0, 2, 4]
    assert improvement_indices([1.0, 2.0, 2.0], "maximize") == [0, 1]


def test_rolling_mean_waits_for_a_full_window() -> None:
    assert rolling_mean([1.0, 2.0, 3.0, 4.0], window=2) == [None, 1.5, 2.5, 3.5]
    assert rolling_mean([1.0], window=3) == [None]
    with pytest.raises(ValueError, match="window"):
        rolling_mean([1.0], window=0)


def test_quantile_interpolates() -> None:
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert quantile([7.0], 0.9) == 7.0
    assert math.isnan(quantile([], 0.5))


def test_robust_bins_need_spread_and_enough_values() -> None:
    assert robust_bins([1.0, 2.0, 3.0]) is None
    assert robust_bins([2.0] * 8) is None
    bins = robust_bins([float(i) for i in range(100)])
    assert bins is not None
    assert bins["start"] == 0.0 and bins["end"] == 99.0
    assert (bins["end"] - bins["start"]) / bins["size"] <= 200


def test_robust_bins_ignore_an_outlier() -> None:
    values: List[float] = [float(i % 10) for i in range(100)] + [10_000.0]
    bins = robust_bins(values)
    assert bins is not None
    assert bins["size"] <= (10_000.0 / 200) + 1e-9


def test_only_complete_trials_with_a_value_are_selected() -> None:
    trials = [
        _rec(0, 1.0),
        _rec(1, None, TrialState.PRUNED),
        _rec(2, None),
        _rec(3, 2.0, TrialState.FAILED),
    ]
    assert [t.number for t in completed_values(trials)] == [0]


def test_summary_counts_and_statistics() -> None:
    trials = [
        _rec(0, 4.0, duration=2.0),
        _rec(1, 2.0, duration=4.0),
        _rec(2, 3.0),
        _rec(3, None, TrialState.PRUNED),
        _rec(4, None, TrialState.FAILED),
    ]
    out = summarize(trials, "minimize")
    assert out["n_complete"] == 3
    assert out["n_pruned"] == 1 and out["n_failed"] == 1
    assert out["failure_rate"] == pytest.approx(1 / 5)
    assert out["best"] == 2.0
    assert out["mean"] == pytest.approx(3.0)
    assert out["median"] == 3.0
    assert out["std"] == pytest.approx(math.sqrt(2 / 3))
    assert out["since_last_improvement"] == 1.0
    assert out["mean_duration"] == pytest.approx(3.0)


def test_summary_of_an_empty_history() -> None:
    out = summarize([], "maximize")
    assert out["n_complete"] == 0
    assert out["failure_rate"] is None and out["best"] is None


def test_robust_bins_default_quantiles_are_the_dashboard_ones() -> None:
    values = [float(i * i % 97) for i in range(120)]
    assert ROBUST_QUANTILES == (0.2, 0.8)
    assert robust_bins(values) == robust_bins(values, (0.2, 0.8))


def test_robust_bins_quantile_range_sets_the_bin_width() -> None:
    values = [float(i) for i in range(200)]
    narrow = robust_bins(values, (0.4, 0.6))
    default = robust_bins(values)
    wide = robust_bins(values, (0.05, 0.95))
    assert narrow is not None and default is not None and wide is not None
    assert narrow["size"] < default["size"] < wide["size"]
    assert narrow["start"] == default["start"] == wide["start"] == 0.0


@pytest.mark.parametrize(
    "bad", [(0.8, 0.2), (0.5, 0.5), (-0.1, 0.8), (0.2, 1.1)], ids=str
)
def test_robust_bins_reject_invalid_quantile_range(bad) -> None:
    with pytest.raises(ValueError, match="quantile_range"):
        robust_bins([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], bad)
