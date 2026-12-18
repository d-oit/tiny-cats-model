"""Tests for the action SHA pin guardrail (issue #252)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_action_pins.py"
SHA = "3d3c42e5aac5ba805825da76410c181273ba90b1"


def _run(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_moving_tag_fails(tmp_path: Path) -> None:
    workflow = tmp_path / "workflow.yml"
    workflow.write_text(
        "jobs:\n  build:\n    steps:\n      - uses: actions/checkout@v7\n"
    )
    result = _run(tmp_path)
    assert result.returncode == 1
    assert "moving ref" in result.stdout


def test_full_reviewed_sha_passes(tmp_path: Path) -> None:
    workflow = tmp_path / "workflow.yml"
    workflow.write_text(
        f"jobs:\n  build:\n    steps:\n      - uses: actions/checkout@{SHA} # v7\n"
    )
    result = _run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_local_action_is_valid(tmp_path: Path) -> None:
    workflow = tmp_path / "workflow.yml"
    workflow.write_text(
        "jobs:\n  build:\n    steps:\n      - uses: ./.github/actions/local\n"
    )
    assert _run(tmp_path).returncode == 0


def test_missing_path_fails(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    result = _run(missing)
    assert result.returncode == 1
    assert "path does not exist" in result.stdout
    assert str(missing) in result.stdout


def test_repository_workflows_are_pinned() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
