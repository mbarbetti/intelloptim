"""Matplotlib figures of a study's results.

The helpers behind :meth:`~intelloptim.client.StudyResults.plot_history` and
its siblings. They follow the dashboard's rules: only completed trials with a
value are drawn, the best value is the highlight colour, and the colour scale
of the scatter plot is reversed when minimizing, so that the best trials are
always at the same end of the scale. Matplotlib is imported when a figure is drawn, so
the base install does not need it; install it with
``pip install "intelloptim[plot]"``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from intelloptim._internal.schemas import ImportanceResponse, TrialRecord
from intelloptim.analysis import (
    ROBUST_QUANTILES,
    completed_values,
    improvement_indices,
    robust_bins,
    rolling_mean,
    running_best,
)

HIGHLIGHT = "#7c40ec"
"""Colour of the best value, as in the dashboard."""

MUTED = "#9aa2ac"
"""Colour of the individual trials."""

MEAN_COLOR = "#000000"
"""Colour of the rolling mean of :func:`history`; the grey of the trials would hide it."""

HISTORY_MARKER_SIZE = 14.0
"""Default area, in points squared, of the trial markers of :func:`history`."""

SCATTER_MARKER_SIZE = 18.0
"""Default area, in points squared, of the markers of :func:`scatter`."""

_IMPROVEMENT_SCALE = 30.0 / HISTORY_MARKER_SIZE

_PLOT_EXTRA_HINT = 'Plotting needs Matplotlib: pip install "intelloptim[plot]"'


def _pyplot() -> Any:
    """Import ``matplotlib.pyplot`` or explain how to install it.

    Raises:
        ImportError: If Matplotlib is not installed.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(_PLOT_EXTRA_HINT) from exc
    return plt


def _check_size(size: Optional[float], default: float) -> float:
    """Return *size*, or *default* if it is ``None``.

    Raises:
        ValueError: If *size* is not positive.
    """
    if size is None:
        return default
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    return float(size)


def _axes(ax: Optional[Any]) -> Any:
    """Return *ax*, or the axes of a new figure."""
    if ax is not None:
        return ax
    _, new_ax = _pyplot().subplots()
    return new_ax


def history(
    trials: Sequence[TrialRecord],
    direction: str,
    ax: Optional[Any] = None,
    *,
    color: Optional[Any] = None,
    size: Optional[float] = None,
) -> Any:
    """Draw the value of each completed trial, the running best and a rolling mean.

    Args:
        trials (Sequence[TrialRecord]): The trial history.
        direction (str): ``"minimize"`` or ``"maximize"``.
        ax (Optional[Any]): Matplotlib axes to draw on. Defaults to ``None``,
            which creates a new figure.
        color (Optional[Any]): Matplotlib colour of the running best and of the
            improvement points. Defaults to ``None``, which uses
            :data:`HIGHLIGHT`.
        size (Optional[float]): Area of the trial markers, in points squared;
            the improvement points are drawn about twice as large. Defaults to
            ``None``, which uses :data:`HISTORY_MARKER_SIZE`.

    Returns:
        Any: The Matplotlib figure.

    Raises:
        ImportError: If Matplotlib is not installed.
        ValueError: If *size* is not positive.
    """
    marker = _check_size(size, HISTORY_MARKER_SIZE)
    highlight = HIGHLIGHT if color is None else color
    axes = _axes(ax)
    done = completed_values(trials)
    numbers = [t.number for t in done]
    values = [float(t.value) for t in done if t.value is not None]
    axes.scatter(numbers, values, s=marker, color=MUTED, label="trial")
    if values:
        axes.step(
            numbers,
            running_best(values, direction),
            where="post",
            color=highlight,
            label="best",
        )
        pick = improvement_indices(values, direction)
        axes.scatter(
            [numbers[i] for i in pick],
            [values[i] for i in pick],
            s=marker * _IMPROVEMENT_SCALE,
            color=highlight,
            zorder=3,
        )
        mean = rolling_mean(values)
        pts = [(n, m) for n, m in zip(numbers, mean, strict=True) if m is not None]
        if pts:
            axes.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=MEAN_COLOR,
                linewidth=1,
                label="rolling mean",
            )
    axes.set_xlabel("trial")
    axes.set_ylabel("objective value")
    axes.legend()
    return axes.figure


def importance(
    result: ImportanceResponse,
    ax: Optional[Any] = None,
    *,
    color: Optional[Any] = None,
) -> Any:
    """Draw the parameter importance as horizontal bars.

    Args:
        result (ImportanceResponse): The importance read from the server.
        ax (Optional[Any]): Matplotlib axes to draw on. Defaults to ``None``,
            which creates a new figure.
        color (Optional[Any]): Matplotlib colour of the bars. Defaults to
            ``None``, which uses :data:`HIGHLIGHT`.

    Returns:
        Any: The Matplotlib figure.

    Raises:
        ImportError: If Matplotlib is not installed.
        ValueError: If the importance is not available.
    """
    if not result.available:
        raise ValueError(f"importance is not available: {result.reason}")
    axes = _axes(ax)
    ordered = sorted(result.importances.items(), key=lambda kv: kv[1])
    axes.barh(
        [k for k, _ in ordered],
        [v for _, v in ordered],
        color=HIGHLIGHT if color is None else color,
    )
    axes.set_xlabel("importance")
    return axes.figure


def _param_values(trials: Sequence[TrialRecord], name: str) -> Dict[int, Any]:
    """Map trial number to the value of parameter *name*.

    Raises:
        ValueError: If no trial has that parameter.
    """
    out = {t.number: t.params[name] for t in trials if name in t.params}
    if not out and trials:
        known = sorted({k for t in trials for k in t.params})
        raise ValueError(f"unknown parameter {name!r}; known parameters: {known}")
    return out


def scatter(
    trials: Sequence[TrialRecord],
    direction: str,
    x: str,
    y: Optional[str] = None,
    ax: Optional[Any] = None,
    *,
    cmap: Optional[Any] = None,
    size: Optional[float] = None,
) -> Any:
    """Draw a parameter against another parameter or against the objective.

    Against the objective the colour is the trial number; against another
    parameter it is the objective value, with the scale reversed when
    minimizing so that the best trials are always at the same end of the scale.

    Args:
        trials (Sequence[TrialRecord]): The trial history.
        direction (str): ``"minimize"`` or ``"maximize"``.
        x (str): Parameter on the horizontal axis.
        y (Optional[str]): Parameter on the vertical axis, or ``None`` for the
            objective value.
        ax (Optional[Any]): Matplotlib axes to draw on. Defaults to ``None``,
            which creates a new figure.
        cmap (Optional[Any]): Matplotlib colormap, as a name or an object, used
            as given. Defaults to ``None``, which uses ``"viridis"`` for the
            trial number and ``"viridis_r"`` or ``"viridis"`` for the objective
            value when minimizing or maximizing. To keep the best trials at the same
            end of the scale with another map, pass its reversed form (for
            example ``"plasma_r"``) when minimizing.
        size (Optional[float]): Area of the markers, in points squared. Defaults
            to ``None``, which uses :data:`SCATTER_MARKER_SIZE`.

    Returns:
        Any: The Matplotlib figure.

    Raises:
        ImportError: If Matplotlib is not installed.
        ValueError: If a name is not a parameter of the study, or if *size* is
            not positive.
    """
    marker = _check_size(size, SCATTER_MARKER_SIZE)
    done = completed_values(trials)
    xs = _param_values(done, x)
    ys = _param_values(done, y) if y is not None else {}
    axes = _axes(ax)
    rows = [t for t in done if t.number in xs and (y is None or t.number in ys)]
    px = [xs[t.number] for t in rows]
    if y is None:
        py = [float(t.value) for t in rows if t.value is not None]
        color: List[float] = [float(t.number) for t in rows]
        default_cmap = "viridis"
        label = "trial"
    else:
        py = [ys[t.number] for t in rows]
        color = [float(t.value) for t in rows if t.value is not None]
        default_cmap = "viridis_r" if direction == "minimize" else "viridis"
        label = "objective value"
    points = axes.scatter(
        px, py, c=color, cmap=default_cmap if cmap is None else cmap, s=marker
    )
    axes.figure.colorbar(points, ax=axes, label=label)
    axes.set_xlabel(x)
    axes.set_ylabel(y if y is not None else "objective value")
    return axes.figure


def distribution(
    trials: Sequence[TrialRecord],
    name: Optional[str] = None,
    ax: Optional[Any] = None,
    *,
    bins: Optional[int] = None,
    quantile_range: Tuple[float, float] = ROBUST_QUANTILES,
    color: Optional[Any] = None,
) -> Any:
    """Draw the histogram of a parameter or of the objective value.

    By default the bins come from :func:`~intelloptim.analysis.robust_bins`,
    which sets their width from the range between two quantiles so that outliers
    do not stretch them. A parameter with non-numeric choices is drawn as a bar
    chart of counts, and *bins* and *quantile_range* do not apply to it.

    Args:
        trials (Sequence[TrialRecord]): The trial history.
        name (Optional[str]): Parameter name, or ``None`` for the objective.
        ax (Optional[Any]): Matplotlib axes to draw on. Defaults to ``None``,
            which creates a new figure.
        bins (Optional[int]): Number of equal-width bins over the whole range of
            the values. Defaults to ``None``, which uses the robust strategy.
        quantile_range (Tuple[float, float]): Lower and upper quantile of the
            robust strategy. Defaults to :data:`~intelloptim.analysis.ROBUST_QUANTILES`,
            the dashboard's choice. Ignored when *bins* is given.
        color (Optional[Any]): Matplotlib colour of the bars. Defaults to
            ``None``, which uses :data:`HIGHLIGHT`.

    Returns:
        Any: The Matplotlib figure.

    Raises:
        ImportError: If Matplotlib is not installed.
        ValueError: If *name* is not a parameter of the study, if *bins* is not
            positive or if *quantile_range* is not two increasing quantiles in
            ``[0, 1]``.
    """
    if bins is not None and bins < 1:
        raise ValueError(f"bins must be positive, got {bins}")
    bar_color = HIGHLIGHT if color is None else color
    done = completed_values(trials)
    axes = _axes(ax)
    if name is None:
        data: List[Any] = [float(t.value) for t in done if t.value is not None]
    else:
        data = list(_param_values(done, name).values())
    numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data)
    if data and not numeric:
        counts: Dict[str, int] = {}
        for v in data:
            counts[str(v)] = counts.get(str(v), 0) + 1
        axes.bar(list(counts), list(counts.values()), color=bar_color)
    elif bins is not None:
        axes.hist(data, bins=bins, color=bar_color)
    else:
        robust = robust_bins(data, quantile_range)
        if robust is None:
            axes.hist(data, bins=10, color=bar_color)
        else:
            n = max(1, round((robust["end"] - robust["start"]) / robust["size"]))
            axes.hist(
                data, bins=n, range=(robust["start"], robust["end"]), color=bar_color
            )
    axes.set_xlabel(name if name is not None else "objective value")
    axes.set_ylabel("count")
    return axes.figure


__all__: List[str] = []
