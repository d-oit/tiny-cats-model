"""Tests for the skills validation guardrail (issue #253)."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "validate-skills.py"

VALID_SKILL = "---\nname: {name}\ndescription: A valid test skill.\n---\n# Body\n"
INVALID_SKILL = "---\nname: {name}\ndescription: ''\n---\n# Body\n"


def _run(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _write_skill(root: Path, name: str, template: str = VALID_SKILL) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(template.format(name=name))
    return skill_dir


def test_missing_directory_fails(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    result = _run(missing)
    assert result.returncode == 1
    assert "does not exist" in result.stdout
    assert str(missing) in result.stdout
    assert "passed validation" not in result.stdout


def test_empty_directory_fails(tmp_path: Path) -> None:
    result = _run(tmp_path)
    assert result.returncode == 1
    assert "no skills discovered" in result.stdout
    assert str(tmp_path) in result.stdout
    assert "passed validation" not in result.stdout


def test_hidden_only_directory_fails(tmp_path: Path) -> None:
    _write_skill(tmp_path, ".hidden")
    result = _run(tmp_path)
    assert result.returncode == 1
    assert "no skills discovered" in result.stdout
    assert "passed validation" not in result.stdout


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root ignores directory permissions",
)
def test_unreadable_directory_fails(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        result = _run(locked)
    finally:
        locked.chmod(stat.S_IRWXU)
    assert result.returncode == 1
    assert "not readable" in result.stdout
    assert str(locked) in result.stdout
    assert "passed validation" not in result.stdout


def test_one_valid_skill_passes(tmp_path: Path) -> None:
    _write_skill(tmp_path, "valid-skill")
    result = _run(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "All 1 skills passed validation!" in result.stdout


def test_mixed_valid_and_malformed_fails(tmp_path: Path) -> None:
    _write_skill(tmp_path, "good-skill")
    _write_skill(tmp_path, "bad-skill", INVALID_SKILL)
    result = _run(tmp_path)
    assert result.returncode == 1
    assert "bad-skill" in result.stdout
    assert "good-skill" in result.stdout
    assert "1 skill(s) with errors" in result.stdout


def test_default_repository_skills_pass() -> None:
    result = _run(ROOT / ".agents" / "skills")
    assert result.returncode == 0, result.stdout + result.stderr
