"""Render every plot helper to a PNG file for visual inspection.

The assertions only check that a valid image is written. The point of the
module is the folder ``plot_output/`` next to it, which is git-ignored: run
``pytest tests/unit/client/test_plot_gallery.py`` and open the images to judge
colours, labels and layout. Each run overwrites the previous files.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Iterator, List, Optional

import numpy as np
import pytest

from intelloptim._internal.schemas import ImportanceResponse, TrialRecord, TrialState

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from intelloptim.client import plot  # noqa: E402

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "plot_output")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SEED = 42


def _study(n_trials: int = 60, direction: str = "minimize") -> List[TrialRecord]:
    """Build a seeded synthetic run that improves over time.

    The objective depends mostly on ``lr`` and on the optimizer, so the
    importance and scatter plots have a visible structure. Every tenth trial is
    pruned and every twentieth failed, to exercise the state handling.
    """
    rng = np.random.default_rng(SEED)
    sign = 1.0 if direction == "minimize" else -1.0
    optimizers = ["sgd", "adam", "rmsprop"]
    offset = {"sgd": 0.6, "adam": 0.0, "rmsprop": 0.3}
    records: List[TrialRecord] = []
    for i in range(n_trials):
        lr = float(10 ** rng.uniform(-4, -1))
        momentum = float(rng.uniform(0.0, 0.99))
        optimizer = optimizers[int(rng.integers(len(optimizers)))]
        value: Optional[float] = (
            (np.log10(lr) + 2.5) ** 2 * 0.4
            + offset[optimizer]
            + 0.1 * momentum
            + 2.0 * np.exp(-i / 20.0)
            + float(rng.normal(0.0, 0.05))
        )
        state = TrialState.COMPLETE
        if i % 20 == 19:
            state, value = TrialState.FAILED, None
        elif i % 10 == 9:
            state, value = TrialState.PRUNED, None
        records.append(
            TrialRecord(
                number=i,
                trial_id=f"t{i}",
                state=state,
                value=None if value is None else sign * float(value),
                params={"lr": lr, "momentum": momentum, "optimizer": optimizer},
            )
        )
    return records


@pytest.fixture(scope="module")
def output_dir() -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    return OUTPUT_DIR


@pytest.fixture
def save(output_dir: str) -> Iterator[Callable[[Any, str], str]]:
    """Return a function that saves a figure as ``<name>.png`` and closes it."""
    opened: List[Any] = []

    def _save(fig: Any, name: str) -> str:
        path = os.path.join(output_dir, f"{name}.png")
        fig.set_size_inches(7, 4.5)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        opened.append(fig)
        return path

    yield _save
    for fig in opened:
        plt.close(fig)


def _assert_png(path: str) -> None:
    assert os.path.isfile(path)
    with open(path, "rb") as handle:
        assert handle.read(len(PNG_SIGNATURE)) == PNG_SIGNATURE
    assert os.path.getsize(path) > 5_000


@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_history_gallery(save, direction: str) -> None:
    fig = plot.history(_study(direction=direction), direction)
    _assert_png(save(fig, f"history_{direction}"))


def test_history_gallery_few_trials(save) -> None:
    fig = plot.history(_study(n_trials=4), "minimize")
    _assert_png(save(fig, "history_few_trials"))


def test_importance_gallery(save) -> None:
    importances: Dict[str, float] = {"lr": 0.62, "optimizer": 0.28, "momentum": 0.10}
    fig = plot.importance(ImportanceResponse(available=True, importances=importances))
    _assert_png(save(fig, "importance"))


@pytest.mark.parametrize(
    ("x", "y"),
    [
        ("lr", None),
        ("momentum", None),
        ("lr", "momentum"),
        ("optimizer", None),
        ("optimizer", "lr"),
    ],
    ids=[
        "lr-objective",
        "momentum-objective",
        "lr-momentum",
        "cat-objective",
        "cat-lr",
    ],
)
@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_scatter_gallery(save, x: str, y: Optional[str], direction: str) -> None:
    fig = plot.scatter(_study(direction=direction), direction, x, y)
    _assert_png(save(fig, f"scatter_{direction}_{x}_{y or 'objective'}"))


@pytest.mark.parametrize("name", [None, "lr", "momentum", "optimizer"])
def test_distribution_gallery(save, name: Optional[str]) -> None:
    fig = plot.distribution(_study(), name)
    _assert_png(save(fig, f"distribution_{name or 'objective'}"))


def test_drawing_on_given_axes_gallery(save) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    trials = _study()
    plot.history(trials, "minimize", ax=axes[0][0])
    plot.importance(
        ImportanceResponse(
            available=True,
            importances={"lr": 0.62, "optimizer": 0.28, "momentum": 0.10},
        ),
        ax=axes[0][1],
    )
    plot.scatter(trials, "minimize", "lr", ax=axes[1][0])
    plot.distribution(trials, "optimizer", ax=axes[1][1])
    path = save(fig, "overview_on_given_axes")
    _assert_png(path)


def test_styled_gallery(save) -> None:
    trials = _study()
    cases = {
        "styled_history": plot.history(trials, "minimize", color="#d62728", size=40),
        "styled_scatter": plot.scatter(
            trials, "minimize", "momentum", "lr", cmap="plasma_r", size=60
        ),
        "styled_importance": plot.importance(
            ImportanceResponse(
                available=True, importances={"lr": 0.62, "optimizer": 0.28}
            ),
            color="#2ca02c",
        ),
        "distribution_bins_30": plot.distribution(trials, None, bins=30),
        "distribution_narrow_quantiles": plot.distribution(
            trials, None, quantile_range=(0.4, 0.6), color="#ff7f0e"
        ),
        "distribution_wide_quantiles": plot.distribution(
            trials, None, quantile_range=(0.05, 0.95), color="#ff7f0e"
        ),
    }
    for name, fig in cases.items():
        _assert_png(save(fig, name))
