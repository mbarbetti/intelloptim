"""Render the figures of the plotting guide into ``docs/images``.

The figures come from the real plot helpers of the SDK, applied to a seeded
synthetic study, so that they can be rebuilt without a server. The parameter
importance is not computed: the server derives it from the trial history, so
the guide shows illustrative values. Run it from the repository root with the
``plot`` extra installed::

    python scripts/generate_plot_images.py

Pass ``--output DIR`` to write somewhere else.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from intelloptim._internal.schemas import (  # noqa: E402
    ImportanceResponse,
    TrialRecord,
    TrialState,
)
from intelloptim.client import plot  # noqa: E402

SEED = 42
N_TRIALS = 80
DPI = 110
SIZE = (7.0, 4.2)
DEFAULT_OUTPUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "images"
)
IMPORTANCE = {"lr": 0.62, "optimizer": 0.28, "momentum": 0.10}


def synthetic_study(n_trials: int = N_TRIALS) -> List[TrialRecord]:
    """Build a seeded run of a minimization that improves over time.

    The objective depends mostly on ``lr`` (sampled on a log scale) and on the
    categorical ``optimizer``. Every tenth trial is pruned and every twentieth
    failed, as in a real study.

    Args:
        n_trials (int): Number of trials to generate.

    Returns:
        List[TrialRecord]: The trial history, in trial order.
    """
    rng = np.random.default_rng(SEED)
    optimizers = ["sgd", "adam", "rmsprop"]
    offset = {"sgd": 0.6, "adam": 0.0, "rmsprop": 0.3}
    records: List[TrialRecord] = []
    for i in range(n_trials):
        lr = float(10 ** rng.uniform(-4, -1))
        momentum = float(rng.uniform(0.0, 0.99))
        optimizer = optimizers[int(rng.integers(len(optimizers)))]
        value: Optional[float] = float(
            (np.log10(lr) + 2.5) ** 2 * 0.4
            + offset[optimizer]
            + 0.1 * momentum
            + 2.0 * np.exp(-i / 20.0)
            + rng.normal(0.0, 0.05)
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
                value=value,
                params={"lr": lr, "momentum": momentum, "optimizer": optimizer},
            )
        )
    return records


def _sized(fig: plt.Figure) -> plt.Figure:
    """Give a single-panel figure the common size of the guide."""
    fig.set_size_inches(*SIZE)
    return fig


def _save(fig: plt.Figure, directory: str, name: str) -> str:
    path = os.path.join(directory, f"{name}.png")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def build_figures(trials: List[TrialRecord]) -> Dict[str, plt.Figure]:
    """Draw every figure of the guide.

    Args:
        trials (List[TrialRecord]): The trial history to plot.

    Returns:
        Dict[str, plt.Figure]: The figures, by the file name they are saved as.
    """
    importance = ImportanceResponse(available=True, importances=IMPORTANCE)
    figures: Dict[str, plt.Figure] = {
        "plot-history": _sized(plot.history(trials, "minimize")),
        "plot-importance": _sized(plot.importance(importance)),
        "plot-scatter-objective": _sized(plot.scatter(trials, "minimize", "lr")),
        "plot-scatter-parameters": _sized(
            plot.scatter(trials, "minimize", "momentum", "lr")
        ),
        "plot-distribution": _sized(plot.distribution(trials)),
        "plot-distribution-categorical": _sized(plot.distribution(trials, "optimizer")),
    }

    # The snippet of the guide, "Personalize a figure".
    fig = plot.scatter(trials, "minimize", "lr", "momentum", cmap="plasma_r", size=45)
    ax, colorbar_ax = fig.axes
    ax.set_xscale("log")
    ax.set_xlabel("learning rate")
    ax.set_ylabel("momentum")
    ax.set_title("Momentum against learning rate")
    ax.collections[0].set_clim(0.5, 2.5)
    colorbar_ax.set_ylabel("validation loss")
    figures["plot-customized"] = _sized(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    plot.distribution(trials, ax=axes[0])
    axes[0].set_title("default")
    plot.distribution(trials, ax=axes[1], quantile_range=(0.4, 0.6), color="#ff7f0e")
    axes[1].set_title("quantile_range=(0.4, 0.6)")
    plot.distribution(trials, ax=axes[2], bins=12, color="#2ca02c")
    axes[2].set_title("bins=12")
    figures["plot-distribution-options"] = fig

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    plot.history(trials, "minimize", ax=axes[0, 0])
    plot.importance(importance, ax=axes[0, 1])
    plot.scatter(trials, "minimize", "lr", ax=axes[1, 0])
    plot.distribution(trials, "optimizer", ax=axes[1, 1])
    figures["plot-overview"] = fig
    return figures


def main(argv: Optional[List[str]] = None) -> int:
    """Write the figures.

    Args:
        argv (Optional[List[str]]): Command line; defaults to ``sys.argv``.

    Returns:
        int: The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="target directory")
    args = parser.parse_args(argv)
    os.makedirs(args.output, exist_ok=True)
    for name, fig in build_figures(synthetic_study()).items():
        print(_save(fig, args.output, name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
