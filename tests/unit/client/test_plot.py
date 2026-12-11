"""Matplotlib figures of a study's results."""

from __future__ import annotations

from typing import Iterator, List, Optional

import pytest

from intelloptim._internal.schemas import ImportanceResponse, TrialRecord, TrialState

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from matplotlib.colors import to_rgba  # noqa: E402

from intelloptim.analysis import robust_bins  # noqa: E402
from intelloptim.client import plot  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    matplotlib.pyplot.close("all")


def _trials(n: int = 12) -> List[TrialRecord]:
    out = [
        TrialRecord(
            number=i,
            trial_id=str(i),
            state=TrialState.COMPLETE,
            value=float((i - 6) ** 2),
            params={"x": float(i), "kind": "a" if i % 2 else "b"},
        )
        for i in range(n)
    ]
    out.append(
        TrialRecord(
            number=n, trial_id=str(n), state=TrialState.PRUNED, params={"x": 0.0}
        )
    )
    return out


def test_history_draws_trials_and_best() -> None:
    fig = plot.history(_trials(), "minimize")
    ax = fig.axes[0]
    assert ax.get_xlabel() == "trial"
    assert len(ax.lines) >= 2  # running best and rolling mean


def test_history_without_completed_trials_still_draws() -> None:
    fig = plot.history([], "maximize")
    assert fig.axes[0].get_ylabel() == "objective value"


def test_importance_bars_and_unavailable() -> None:
    fig = plot.importance(
        ImportanceResponse(available=True, importances={"a": 0.2, "b": 0.8})
    )
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["a", "b"]
    with pytest.raises(ValueError, match="not available"):
        plot.importance(ImportanceResponse(available=False, reason="few trials"))


@pytest.mark.parametrize("y", [None, "kind"])
def test_scatter_modes(y: Optional[str]) -> None:
    fig = plot.scatter(_trials(), "minimize", "x", y)
    assert fig.axes[0].get_xlabel() == "x"


def test_scatter_unknown_parameter() -> None:
    with pytest.raises(ValueError, match="unknown parameter"):
        plot.scatter(_trials(), "minimize", "nope")


@pytest.mark.parametrize("name", [None, "x", "kind"])
def test_distribution_variants(name: Optional[str]) -> None:
    fig = plot.distribution(_trials(), name)
    assert fig.axes[0].get_ylabel() == "count"


def _many(n: int = 200) -> List[TrialRecord]:
    return [
        TrialRecord(
            number=i,
            trial_id=str(i),
            state=TrialState.COMPLETE,
            value=float(i),
            params={"x": float(i % 37)},
        )
        for i in range(n)
    ]


def test_history_color_and_size() -> None:
    fig = plot.history(_trials(), "minimize", color="red", size=40)
    ax = fig.axes[0]
    assert ax.lines[0].get_color() == "red"
    trial_points, improvements = ax.collections[0], ax.collections[1]
    assert list(trial_points.get_sizes()) == [40.0]
    assert list(improvements.get_sizes())[0] == pytest.approx(40.0 * 30.0 / 14.0)
    assert tuple(improvements.get_facecolor()[0]) == to_rgba("red")


def test_history_defaults_are_unchanged() -> None:
    fig = plot.history(_trials(), "minimize")
    ax = fig.axes[0]
    assert ax.lines[0].get_color() == plot.HIGHLIGHT
    assert list(ax.collections[0].get_sizes()) == [14.0]
    assert list(ax.collections[1].get_sizes()) == [30.0]


def test_history_rolling_mean_is_black_and_not_the_colour_of_the_trials() -> None:
    fig = plot.history(_trials(), "minimize")
    lines = {line.get_label(): line for line in fig.axes[0].lines}
    assert to_rgba(lines["rolling mean"].get_color()) == to_rgba("black")
    assert plot.MEAN_COLOR != plot.MUTED
    # a custom colour is for the best value only; the mean stays readable
    custom = plot.history(_trials(), "minimize", color="red")
    mean = {line.get_label(): line for line in custom.axes[0].lines}["rolling mean"]
    assert to_rgba(mean.get_color()) == to_rgba("black")


@pytest.mark.parametrize("size", [0, -3.0])
def test_marker_size_must_be_positive(size: float) -> None:
    with pytest.raises(ValueError, match="size must be positive"):
        plot.history(_trials(), "minimize", size=size)
    with pytest.raises(ValueError, match="size must be positive"):
        plot.scatter(_trials(), "minimize", "x", size=size)


def test_importance_color() -> None:
    result = ImportanceResponse(available=True, importances={"a": 0.2, "b": 0.8})
    fig = plot.importance(result, color="green")
    assert {tuple(p.get_facecolor()) for p in fig.axes[0].patches} == {to_rgba("green")}
    default = plot.importance(result)
    assert tuple(default.axes[0].patches[0].get_facecolor()) == to_rgba(plot.HIGHLIGHT)


def test_scatter_cmap_and_size() -> None:
    fig = plot.scatter(_trials(), "minimize", "x", "x", cmap="plasma", size=50)
    points = fig.axes[0].collections[0]
    assert points.get_cmap().name == "plasma"
    assert list(points.get_sizes()) == [50.0]


@pytest.mark.parametrize(
    ("direction", "y", "expected"),
    [
        ("minimize", None, "viridis"),
        ("minimize", "x", "viridis_r"),
        ("maximize", "x", "viridis"),
    ],
)
def test_scatter_default_cmap_is_unchanged(direction, y, expected) -> None:
    fig = plot.scatter(_trials(), direction, "x", y)
    points = fig.axes[0].collections[0]
    assert points.get_cmap().name == expected
    assert list(points.get_sizes()) == [18.0]


def test_scatter_accepts_a_colormap_object() -> None:
    from matplotlib import colormaps

    fig = plot.scatter(_trials(), "minimize", "x", cmap=colormaps["magma"])
    assert fig.axes[0].collections[0].get_cmap().name == "magma"


def test_distribution_explicit_bins() -> None:
    fig = plot.distribution(_many(), None, bins=7)
    assert len(fig.axes[0].patches) == 7


def test_distribution_color() -> None:
    fig = plot.distribution(_many(), None, color="orange")
    assert {tuple(p.get_facecolor()) for p in fig.axes[0].patches} == {
        to_rgba("orange")
    }


def test_distribution_default_uses_the_robust_strategy() -> None:
    trials = _many()
    expected = robust_bins([float(t.value) for t in trials if t.value is not None])
    assert expected is not None
    n = round((expected["end"] - expected["start"]) / expected["size"])
    fig = plot.distribution(trials, None)
    assert len(fig.axes[0].patches) == n


def test_distribution_quantile_range_changes_the_bins() -> None:
    default = plot.distribution(_many(), None)
    narrow = plot.distribution(_many(), None, quantile_range=(0.45, 0.55))
    assert len(narrow.axes[0].patches) > len(default.axes[0].patches)


def test_distribution_bins_win_over_the_quantile_range() -> None:
    fig = plot.distribution(_many(), None, bins=5, quantile_range=(0.45, 0.55))
    assert len(fig.axes[0].patches) == 5


@pytest.mark.parametrize("bins", [0, -2])
def test_distribution_bins_must_be_positive(bins: int) -> None:
    with pytest.raises(ValueError, match="bins must be positive"):
        plot.distribution(_many(), None, bins=bins)


def test_distribution_rejects_an_invalid_quantile_range() -> None:
    with pytest.raises(ValueError, match="quantile_range"):
        plot.distribution(_many(), None, quantile_range=(0.9, 0.1))


def test_categorical_distribution_ignores_bins_and_takes_a_color() -> None:
    fig = plot.distribution(_trials(), "kind", bins=3, color="purple")
    patches = fig.axes[0].patches
    assert len(patches) == 2
    assert {tuple(p.get_facecolor()) for p in patches} == {to_rgba("purple")}


def test_study_results_methods_pass_the_options_through(monkeypatch) -> None:
    from intelloptim.client.results import StudyResults

    results = StudyResults.__new__(StudyResults)
    results._direction = "minimize"
    monkeypatch.setattr(StudyResults, "iter_trials", lambda self: iter(_many()))
    monkeypatch.setattr(
        StudyResults,
        "importance",
        lambda self: ImportanceResponse(available=True, importances={"a": 1.0}),
    )
    assert len(results.plot_distribution(bins=4, color="red").axes[0].patches) == 4
    assert (
        results.plot_history(color="red", size=20).axes[0].lines[0].get_color() == "red"
    )
    scatter = results.plot_scatter("x", cmap="magma", size=33)
    assert scatter.axes[0].collections[0].get_cmap().name == "magma"
    bars = results.plot_importance(color="red").axes[0].patches
    assert tuple(bars[0].get_facecolor()) == to_rgba("red")


def test_missing_matplotlib_gives_an_install_hint(monkeypatch) -> None:
    import builtins

    real = builtins.__import__

    def fake(name, *args, **kwargs):  # type: ignore[no-untyped-def]
        if name.startswith("matplotlib"):
            raise ImportError("no matplotlib")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ImportError, match=r"intelloptim\[plot\]"):
        plot.history([], "minimize")
