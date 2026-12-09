"""Matplotlib figures of a study's results."""

from __future__ import annotations

from typing import List, Optional

import pytest

from intelloptim._internal.schemas import ImportanceResponse, TrialRecord, TrialState

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from intelloptim.client import plot  # noqa: E402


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
