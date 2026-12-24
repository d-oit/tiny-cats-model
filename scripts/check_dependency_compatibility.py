#!/usr/bin/env python3
"""scripts/check_dependency_compatibility.py

Dependency guardrail sensor for issue #264: parse requirement files with
proper requirement parsing (not regex) and verify that every constrained
dependency can be resolved to at least one published version on PyPI.

The previous guardrail used a grep regex that hardcoded "onnxruntime 1.24.x
does not exist on PyPI". That stance went stale when 1.24.3 shipped, and the
regex itself misfired in both directions: it matched ``onnxruntime-tools``
(a different package) while missing ``onnxruntime == 1.24.3`` (spaces around
the operator) and accepting the unbounded ``onnxruntime>=1.20``.

This script replaces the regex with:

- Requirement parsing via ``packaging.requirements.Requirement`` so
  whitespace, inline comments, and operator spacing are handled correctly.
- Exact match on ``packaging.utils.canonicalize_name`` so similarly named
  packages (``onnxruntime-tools`` vs ``onnxruntime``) never collide.
- A resolver check: for each constrained requirement, query the PyPI JSON
  API for published versions and confirm at least one satisfies the
  specifier set. This is NOT a "latest version" check -- it only verifies
  that the constraint is satisfiable, not that it pins the newest release.

Usage:
    python scripts/check_dependency_compatibility.py [paths...]

With no paths it checks ``requirements.txt`` and ``requirements-modal.txt``
at the repository root.

Exit codes: 0 all constraints are satisfiable, 1 a file is missing, a
requirement fails to parse, a constraint matches no published version, or
the PyPI query fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version
except ImportError:
    print(
        "::error::The 'packaging' library is required. "
        "Install it with: pip install packaging"
    )
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATHS = (ROOT / "requirements.txt", ROOT / "requirements-modal.txt")
PYPI_JSON_URL = "https://pypi.org/pypi/{name}/json"
REQUEST_TIMEOUT = 15


class DependencyCheckError(Exception):
    """Raised when a dependency check fails (missing file, parse error, etc)."""


def _parse_requirement_line(line: str, path: Path, line_no: int) -> Requirement | None:
    """Parse a single requirement line, returning None for blanks/comments."""
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    # Strip inline comments: packaging.Requirement does not accept them.
    requirement_text = stripped.split("#", 1)[0].strip()
    if not requirement_text:
        return None
    try:
        return Requirement(requirement_text)
    except Exception as exc:
        raise DependencyCheckError(
            f"{path}:{line_no}: failed to parse requirement: {exc}"
        ) from exc


def _load_requirements(path: Path) -> list[Requirement]:
    """Load and parse all requirements from a file."""
    if not path.is_file():
        raise DependencyCheckError(f"requirements file not found: {path}")
    requirements: list[Requirement] = []
    for line_no, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        req = _parse_requirement_line(line, path, line_no)
        if req is not None:
            requirements.append(req)
    return requirements


def _fetch_pypi_versions(name: str) -> set[Version]:
    """Fetch all published versions for a package from the PyPI JSON API."""
    url = PYPI_JSON_URL.format(name=name)
    try:
        with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise DependencyCheckError(f"package not found on PyPI: {name}") from exc
        raise DependencyCheckError(
            f"PyPI query failed for {name}: HTTP {exc.code}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise DependencyCheckError(f"PyPI query failed for {name}: {exc}") from exc
    releases = data.get("releases", {})
    versions: set[Version] = set()
    for version_str, files in releases.items():
        if not files:
            continue
        try:
            versions.add(Version(version_str))
        except Exception:
            continue
    return versions


def _is_satisfiable(requirement: Requirement, available: set[Version]) -> bool:
    """Check if any available version satisfies the requirement's specifier."""
    if not requirement.specifier:
        return True
    for version in available:
        if requirement.specifier.contains(version, prereleases=True):
            return True
    return False


def check_requirements(
    paths: list[Path], version_cache: dict[str, set[Version]] | None = None
) -> list[str]:
    """Check all requirements across the given files. Returns error lines."""
    errors: list[str] = []
    cache = version_cache if version_cache is not None else {}

    for path in paths:
        requirements = _load_requirements(path)
        for req in requirements:
            name = canonicalize_name(req.name)
            if not req.specifier:
                continue
            if name not in cache:
                cache[name] = _fetch_pypi_versions(name)
            available = cache[name]
            if not available:
                errors.append(f"{path}: {req.name} has no published versions on PyPI")
                continue
            if not _is_satisfiable(req, available):
                constraint = str(req.specifier)
                errors.append(
                    f"{path}: {req.name}{constraint} matches no published "
                    f"version on PyPI (available: "
                    f"{sorted(str(v) for v in available)[-5:]})"
                )
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args(argv)

    paths = args.paths if args.paths else [p for p in DEFAULT_PATHS if p.exists()]
    if not paths:
        print("::error::no requirements files to check")
        return 1

    try:
        errors = check_requirements(paths)
    except DependencyCheckError as exc:
        print(f"::error::{exc}")
        return 1

    if errors:
        for error in errors:
            print(f"::error::{error}")
        print(
            f"{len(errors)} unsatisfiable dependency constraint(s). "
            "Align constraints with published PyPI releases."
        )
        return 1

    checked = sum(len(_load_requirements(p)) for p in paths)
    print(f"All dependency constraints are satisfiable ({checked} requirement(s)).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
