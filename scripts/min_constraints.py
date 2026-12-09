"""Write a constraints file that pins every runtime dependency to its lower bound.

The ``lowest`` session of ``noxfile.py`` installs the package with these
constraints and runs the tests, which is how a lower bound in ``pyproject.toml``
is shown to work. Only the dependencies of the package and of the extras you
select are written; development tools, documentation and build requirements
are not part of what users install.

    python scripts/min_constraints.py                        # to standard output
    python scripts/min_constraints.py --extras plot,quantum --output min.txt

Every runtime requirement must have a ``>=`` lower bound, so that a dependency
added without one fails here instead of silently being tested at its latest
version.
"""

from __future__ import annotations

import argparse
import os
import sys
import tomllib
from typing import Dict, List, Optional

from packaging.requirements import Requirement
from packaging.version import Version

PACKAGE = "intelloptim"
PYPROJECT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml"
)
DEFAULT_EXTRAS = ["plot", "quantum", "qmc"]


def lower_bound(requirement: Requirement) -> Version:
    """Return the version of the ``>=`` specifier of a requirement.

    Args:
        requirement (Requirement): A parsed requirement.

    Returns:
        Version: The lower bound.

    Raises:
        ValueError: If the requirement has no ``>=`` specifier.
    """
    bounds = [Version(s.version) for s in requirement.specifier if s.operator == ">="]
    if not bounds:
        raise ValueError(f"{requirement} has no lower bound (>=)")
    return max(bounds)


def runtime_requirements(
    pyproject: Dict[str, object], extras: List[str]
) -> List[Requirement]:
    """Collect the requirements of the base install and of some extras.

    Requirements on the package itself (an extra that includes another) are
    left out; the extras they name are expanded only if listed in *extras*.

    Args:
        pyproject (Dict[str, object]): The parsed ``pyproject.toml``.
        extras (List[str]): Names of the extras to include.

    Returns:
        List[Requirement]: The requirements, in file order.

    Raises:
        KeyError: If an extra is not defined in the project.
    """
    project = pyproject["project"]
    assert isinstance(project, dict)
    available = project.get("optional-dependencies", {})
    unknown = sorted(set(extras) - set(available))
    if unknown:
        raise KeyError(f"unknown extras: {', '.join(unknown)}")
    lines: List[str] = list(project.get("dependencies", []))
    for extra in extras:
        lines.extend(available[extra])
    parsed = [Requirement(line) for line in lines]
    return [r for r in parsed if r.name.lower() != PACKAGE]


def minimum_pins(requirements: List[Requirement]) -> Dict[str, Version]:
    """Return the lowest allowed version of each package.

    A package that appears more than once (for example ``scipy`` in two extras)
    gets the highest of its lower bounds, which is what an install of both
    extras requires.

    Args:
        requirements (List[Requirement]): The requirements to pin.

    Returns:
        Dict[str, Version]: Version by normalized package name.

    Raises:
        ValueError: If a requirement has no lower bound.
    """
    pins: Dict[str, Version] = {}
    for requirement in requirements:
        name = requirement.name.lower().replace("_", "-")
        bound = lower_bound(requirement)
        pins[name] = max(bound, pins[name]) if name in pins else bound
    return pins


def render(pins: Dict[str, Version]) -> str:
    """Format the pins as a constraints file, sorted by package name."""
    return "".join(f"{name}=={pins[name]}\n" for name in sorted(pins))


def main(argv: Optional[List[str]] = None) -> int:
    """Write the constraints file.

    Args:
        argv (Optional[List[str]]): Command line; defaults to ``sys.argv``.

    Returns:
        int: The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--extras",
        default=",".join(DEFAULT_EXTRAS),
        help="comma-separated extras to include (default: %(default)s)",
    )
    parser.add_argument("--output", help="file to write; default is standard output")
    parser.add_argument("--pyproject", default=PYPROJECT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    with open(args.pyproject, "rb") as handle:
        pyproject = tomllib.load(handle)
    extras = [e for e in args.extras.split(",") if e]
    try:
        text = render(minimum_pins(runtime_requirements(pyproject, extras)))
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.output:
        with open(args.output, "w", encoding="utf-8") as out:
            out.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
