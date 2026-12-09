"""The script that renders the figures of the plotting guide."""

from __future__ import annotations

import importlib.util
import os
from typing import Any

import pytest

pytest.importorskip("matplotlib")

SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "scripts",
    "generate_plot_images.py",
)


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("generate_plot_images", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_synthetic_study_is_reproducible_and_has_every_state() -> None:
    script = _load()
    first, second = script.synthetic_study(), script.synthetic_study()
    assert [t.value for t in first] == [t.value for t in second]
    assert {t.state.value for t in first} == {"complete", "pruned", "failed"}
    assert len(first) == script.N_TRIALS


def test_the_script_writes_every_figure_of_the_guide(tmp_path) -> None:
    script = _load()
    assert script.main(["--output", str(tmp_path)]) == 0
    written = sorted(os.listdir(tmp_path))
    assert written == [
        "plot-customized.png",
        "plot-distribution-categorical.png",
        "plot-distribution-options.png",
        "plot-distribution.png",
        "plot-history.png",
        "plot-importance.png",
        "plot-overview.png",
        "plot-scatter-objective.png",
        "plot-scatter-parameters.png",
    ]
    assert all(os.path.getsize(os.path.join(tmp_path, f)) > 5_000 for f in written)


def test_every_image_of_the_guide_is_in_the_repository() -> None:
    root = os.path.dirname(SCRIPT)
    images = os.path.join(os.path.dirname(root), "docs", "images")
    guide = os.path.join(os.path.dirname(root), "docs", "source", "guides")
    with open(os.path.join(guide, "plotting.rst"), encoding="utf-8") as handle:
        text = handle.read()
    referenced = {
        line.split("images/")[1].strip()
        for line in text.splitlines()
        if line.startswith(".. image::")
    }
    assert referenced
    assert all(os.path.isfile(os.path.join(images, name)) for name in referenced)
