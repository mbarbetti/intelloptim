"""Pure calculations on a study's trial history.

The functions here turn a list of objective values into the series behind the
dashboard's plots: the running best, the improvement points, a rolling mean,
summary statistics and robust histogram bins. They use the standard library
only and do no I/O, so the same numbers back the plotting helpers of the SDK and
any script that works on :class:`~intelloptim._internal.schemas.TrialRecord`
data.

Only completed trials with a value take part: callers pass the values of those
trials in trial order and the functions never see pruned or failed trials, with
the exception of :func:`summarize`, which also counts them.

Example::

    from intelloptim.analysis import running_best

    running_best([3.0, 1.0, 2.0], "minimize")   # [3.0, 1.0, 1.0]
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from intelloptim._internal.schemas import TrialRecord, TrialState

ROLLING_WINDOW = 10
"""Default window of :func:`rolling_mean`, in completed trials."""

MAX_TOTAL_BINS = 200
"""Upper bound on the number of bins :func:`robust_bins` proposes."""

ROBUST_QUANTILES: Tuple[float, float] = (0.2, 0.8)
"""Default quantile limits of :func:`robust_bins`, as in the dashboard."""


def _check_direction(direction: str) -> bool:
    """Return ``True`` for ``"minimize"`` and ``False`` for ``"maximize"``.

    Raises:
        ValueError: If *direction* is neither.
    """
    if direction not in ("minimize", "maximize"):
        raise ValueError(
            f"direction must be 'minimize' or 'maximize', got {direction!r}"
        )
    return direction == "minimize"


def completed_values(trials: Sequence[TrialRecord]) -> List[TrialRecord]:
    """Select the trials that enter the plots: complete and with a value.

    Args:
        trials (Sequence[TrialRecord]): A trial history.

    Returns:
        List[TrialRecord]: The ``COMPLETE`` trials whose ``value`` is set, in
        the order given.
    """
    return [t for t in trials if t.state == TrialState.COMPLETE and t.value is not None]


def running_best(values: Sequence[float], direction: str) -> List[float]:
    """Return the best value seen up to each trial.

    Args:
        values (Sequence[float]): Objective values in trial order.
        direction (str): ``"minimize"`` or ``"maximize"``.

    Returns:
        List[float]: For each position, the best value up to and including it.

    Raises:
        ValueError: If *direction* is not ``"minimize"`` or ``"maximize"``.
    """
    minimize = _check_direction(direction)
    out: List[float] = []
    best = math.inf if minimize else -math.inf
    for v in values:
        best = min(best, v) if minimize else max(best, v)
        out.append(best)
    return out


def improvement_indices(values: Sequence[float], direction: str) -> List[int]:
    """Return the positions where a value strictly beats every earlier one.

    Args:
        values (Sequence[float]): Objective values in trial order.
        direction (str): ``"minimize"`` or ``"maximize"``.

    Returns:
        List[int]: Zero-based positions of the improvements, in order. The first
        value is always one.

    Raises:
        ValueError: If *direction* is not ``"minimize"`` or ``"maximize"``.
    """
    minimize = _check_direction(direction)
    out: List[int] = []
    best = math.inf if minimize else -math.inf
    for i, v in enumerate(values):
        if (v < best) if minimize else (v > best):
            out.append(i)
            best = v
    return out


def rolling_mean(
    values: Sequence[float], window: int = ROLLING_WINDOW
) -> List[Optional[float]]:
    """Return the trailing mean over *window* values.

    Args:
        values (Sequence[float]): Objective values in trial order.
        window (int): Number of values per mean. Defaults to
            :data:`ROLLING_WINDOW`.

    Returns:
        List[Optional[float]]: One entry per value. The first ``window - 1``
        entries are ``None`` because the window is not full yet.

    Raises:
        ValueError: If *window* is not positive.
    """
    if window < 1:
        raise ValueError(f"window must be positive, got {window}")
    out: List[Optional[float]] = []
    for i in range(len(values)):
        if i + 1 < window:
            out.append(None)
        else:
            chunk = values[i + 1 - window : i + 1]
            out.append(sum(chunk) / window)
    return out


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Return a quantile by linear interpolation between order statistics.

    Args:
        sorted_values (Sequence[float]): Values in ascending order.
        q (float): Quantile in ``[0, 1]``.

    Returns:
        float: The quantile, or ``nan`` if *sorted_values* is empty.
    """
    n = len(sorted_values)
    if n == 0:
        return math.nan
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return float(
        sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)
    )


def robust_bins(
    values: Sequence[float],
    quantile_range: Tuple[float, float] = ROBUST_QUANTILES,
) -> Optional[Dict[str, float]]:
    """Propose histogram bins that are not stretched by outliers.

    The bin width is set from the range between two quantiles of the values
    (the 20th to the 80th percentile by default), so a few extreme values do not
    collapse the bulk into one bin, and the number of bins is capped at
    :data:`MAX_TOTAL_BINS`. A wider *quantile_range* gives wider bins, and a
    narrower one gives finer bins in the bulk of the data.

    Args:
        values (Sequence[float]): Values to bin.
        quantile_range (Tuple[float, float]): Lower and upper quantile, each in
            ``[0, 1]`` with the lower one smaller. Defaults to
            :data:`ROBUST_QUANTILES`.

    Returns:
        Optional[Dict[str, float]]: ``{"start", "end", "size"}``, or ``None``
        when there are fewer than five values or they are all equal.

    Raises:
        ValueError: If *quantile_range* is not two increasing quantiles in
            ``[0, 1]``.
    """
    lower, upper = quantile_range
    if not 0.0 <= lower < upper <= 1.0:
        raise ValueError(
            f"quantile_range must be two increasing values in [0, 1], got "
            f"{quantile_range!r}"
        )
    if len(values) < 5:
        return None
    ordered = sorted(values)
    lo, hi = ordered[0], ordered[-1]
    if lo == hi:
        return None
    q_low = quantile(ordered, lower)
    q_high = quantile(ordered, upper)
    target_middle = max(5, len(values) // 10)
    size = (
        (q_high - q_low) / target_middle
        if q_high > q_low
        else (hi - lo) / max(10, target_middle)
    )
    if (hi - lo) / size > MAX_TOTAL_BINS:
        size = (hi - lo) / MAX_TOTAL_BINS
    return {"start": float(lo), "end": float(hi), "size": float(size)}


def summarize(
    trials: Sequence[TrialRecord], direction: str
) -> Dict[str, Optional[float]]:
    """Summarize a trial history.

    Args:
        trials (Sequence[TrialRecord]): A trial history, in trial order.
        direction (str): ``"minimize"`` or ``"maximize"``.

    Returns:
        Dict[str, Optional[float]]: ``n_complete``, ``n_pruned``, ``n_failed``,
        ``failure_rate`` (failed divided by complete, pruned and failed;
        ``None`` if there are none), ``best``, ``mean``, ``median``, ``std``
        (population), ``since_last_improvement`` (completed trials since the
        best one) and ``mean_duration`` in seconds. Entries that need completed
        trials are ``None`` when there are none.

    Raises:
        ValueError: If *direction* is not ``"minimize"`` or ``"maximize"``.
    """
    minimize = _check_direction(direction)
    done = completed_values(trials)
    values = [float(t.value) for t in done if t.value is not None]
    n_pruned = sum(1 for t in trials if t.state == TrialState.PRUNED)
    n_failed = sum(1 for t in trials if t.state == TrialState.FAILED)
    finished = len(done) + n_pruned + n_failed
    out: Dict[str, Optional[float]] = {
        "n_complete": float(len(values)),
        "n_pruned": float(n_pruned),
        "n_failed": float(n_failed),
        "failure_rate": (n_failed / finished) if finished else None,
        "best": None,
        "mean": None,
        "median": None,
        "std": None,
        "since_last_improvement": None,
        "mean_duration": None,
    }
    durations = [t.duration_seconds for t in done if t.duration_seconds is not None]
    if durations:
        out["mean_duration"] = sum(durations) / len(durations)
    if not values:
        return out
    n = len(values)
    mean = sum(values) / n
    ordered = sorted(values)
    out["best"] = min(values) if minimize else max(values)
    out["mean"] = mean
    out["median"] = quantile(ordered, 0.5)
    out["std"] = math.sqrt(sum((v - mean) ** 2 for v in values) / n)
    improvements = improvement_indices(values, direction)
    out["since_last_improvement"] = float(n - 1 - improvements[-1])
    return out


__all__ = [
    "MAX_TOTAL_BINS",
    "ROBUST_QUANTILES",
    "ROLLING_WINDOW",
    "completed_values",
    "improvement_indices",
    "quantile",
    "robust_bins",
    "rolling_mean",
    "running_best",
    "summarize",
]
