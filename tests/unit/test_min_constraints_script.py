"""The script that pins every runtime dependency to its lower bound."""

from __future__ import annotations

import importlib.util
import os
import tomllib
from typing import Any, Dict

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(ROOT, "scripts", "min_constraints.py")
PYPROJECT = os.path.join(ROOT, "pyproject.toml")


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("min_constraints", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _project(
    dependencies: list, extras: Dict[str, list] | None = None
) -> Dict[str, Any]:
    return {
        "project": {
            "dependencies": dependencies,
            "optional-dependencies": extras or {},
        }
    }


def test_lower_bounds_become_exact_pins() -> None:
    script = _load()
    pins = script.minimum_pins(
        script.runtime_requirements(
            _project(["numpy>=1.24", "pydantic>=2.6,<3", "Click>=8.1"]), []
        )
    )
    assert script.render(pins) == "click==8.1\nnumpy==1.24\npydantic==2.6\n"


def test_only_the_selected_extras_are_included() -> None:
    script = _load()
    pyproject = _project(
        ["numpy>=1.24"], {"plot": ["matplotlib>=3.9"], "gp": ["torch>=2.3"]}
    )
    names = {r.name for r in script.runtime_requirements(pyproject, ["plot"])}
    assert names == {"numpy", "matplotlib"}


def test_requirements_on_the_package_itself_are_left_out() -> None:
    script = _load()
    pyproject = _project(["numpy>=1.24"], {"all": ["intelloptim[plot]", "scipy>=1.10"]})
    names = {r.name for r in script.runtime_requirements(pyproject, ["all"])}
    assert names == {"numpy", "scipy"}


def test_a_package_in_two_extras_gets_the_highest_bound() -> None:
    script = _load()
    pyproject = _project([], {"a": ["scipy>=1.10"], "b": ["scipy>=1.13"]})
    pins = script.minimum_pins(script.runtime_requirements(pyproject, ["a", "b"]))
    assert str(pins["scipy"]) == "1.13"


def test_a_requirement_without_a_lower_bound_is_refused() -> None:
    script = _load()
    with pytest.raises(ValueError, match="no lower bound"):
        script.minimum_pins(script.runtime_requirements(_project(["numpy"]), []))
    with pytest.raises(ValueError, match="no lower bound"):
        script.minimum_pins(script.runtime_requirements(_project(["numpy<3"]), []))


def test_an_unknown_extra_is_an_error() -> None:
    script = _load()
    with pytest.raises(KeyError, match="nope"):
        script.runtime_requirements(_project([]), ["nope"])


def test_main_writes_the_file_and_reports_errors(tmp_path, capsys) -> None:
    script = _load()
    out = tmp_path / "min.txt"
    assert script.main(["--extras", "plot", "--output", str(out)]) == 0
    assert "numpy==" in out.read_text(encoding="utf-8")
    assert script.main(["--extras", "nope"]) == 2
    assert "unknown extras" in capsys.readouterr().err


def test_every_runtime_dependency_of_the_project_has_a_lower_bound() -> None:
    script = _load()
    with open(PYPROJECT, "rb") as handle:
        pyproject = tomllib.load(handle)
    extras = sorted(pyproject["project"]["optional-dependencies"])
    runtime = [e for e in extras if e not in ("dev", "docs", "samplers")]
    pins = script.minimum_pins(script.runtime_requirements(pyproject, runtime))
    assert {"numpy", "optuna", "pydantic", "httpx", "click"} <= set(pins)
