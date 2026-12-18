#!/usr/bin/env python3
"""scripts/check_action_pins.py

Guardrail sensor for issue #252: every external GitHub Actions reference must
be pinned to a reviewed upstream commit SHA.

A moving reference such as ``actions/checkout@v7`` can change between runs of
the same experiment, so training and CI jobs that hold authenticated services
must use ``owner/repo@<40-char commit SHA>``. Keep a short ``# vN`` comment
on the line so humans can see the intended release. Local actions
(``./.github/actions/...``) stay valid.

Usage:
    python scripts/check_action_pins.py [paths...]

With no paths it scans ``.github/workflows`` and ``.github/actions``. A file or
directory is accepted, which keeps fixture tests fast.

Exit codes: 0 all external references are pinned, 1 a moving reference exists.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATHS = (ROOT / ".github" / "workflows", ROOT / ".github" / "actions")

USES_RE = re.compile(r"^\s*(?:-\s+)?uses:\s*['\"]?(?P<ref>[^'\"\s#]+)['\"]?")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _iter_yaml_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(
                sorted(
                    candidate
                    for candidate in path.rglob("*")
                    if candidate.suffix in (".yml", ".yaml") and candidate.is_file()
                )
            )
        elif path.is_file():
            files.append(path)
    return files


def check_reference(ref: str) -> str | None:
    """Return an error message for a moving ref, or None when it is valid."""
    if ref.startswith("./"):
        return None  # local action or reusable workflow in this repository
    if ref.startswith("docker://"):
        if "@sha256:" in ref:
            return None
        return f"docker action is not pinned by digest: {ref}"
    if "@" not in ref:
        return f"missing @<commit SHA> ref: {ref}"
    _, _, pinned = ref.rpartition("@")
    if not SHA_RE.fullmatch(pinned):
        return f"moving ref (not a 40-char commit SHA): {ref}"
    return None


def check_files(paths: list[Path]) -> list[str]:
    """Return one error line per unpinned external action reference."""
    errors: list[str] = []
    for file_path in _iter_yaml_files(paths):
        lines = file_path.read_text(errors="replace").splitlines()
        for number, line in enumerate(lines, start=1):
            match = USES_RE.match(line)
            if not match:
                continue
            ref = match.group("ref")
            problem = check_reference(ref)
            if problem:
                errors.append(f"{file_path}:{number}: {problem}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args(argv)
    if args.paths:
        missing = [p for p in args.paths if not p.exists()]
        if missing:
            for path in missing:
                print(f"::error::path does not exist: {path}")
            return 1
        paths = args.paths
    else:
        paths = [p for p in DEFAULT_PATHS if p.exists()]
    if not paths:
        print("::error::no workflow or action directories to check")
        return 1
    errors = check_files(paths)
    if errors:
        for error in errors:
            print(f"::error::{error}")
        print(
            f"{len(errors)} moving action reference(s). Pin to a reviewed "
            "commit SHA (see docs/ACTION_PINS.md)."
        )
        return 1
    checked = len(_iter_yaml_files(paths))
    print(f"All external action references are SHA-pinned ({checked} file(s)).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
