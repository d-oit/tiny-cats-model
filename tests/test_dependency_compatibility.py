"""Tests for the dependency compatibility guardrail (issue #264).

Covers: whitespace, comments, similarly named packages, missing files,
incompatible pins, valid constraints, and read/resolution failures.
"""

from __future__ import annotations

import email.message
import json
import sys
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from check_dependency_compatibility import (  # noqa: E402
    DependencyCheckError,
    _is_satisfiable,
    _load_requirements,
    check_requirements,
    main,
)
from packaging.requirements import Requirement  # noqa: E402
from packaging.utils import canonicalize_name  # noqa: E402
from packaging.version import Version  # noqa: E402


def _mock_pypi_response(versions: list[str]) -> dict:
    """Build a fake PyPI JSON API response with the given versions."""
    return {
        "releases": {
            v: [{"filename": f"pkg-{v}.whl", "url": "https://example.com"}]
            for v in versions
        }
    }


def _patch_pypi(versions_map: dict[str, list[str]]):
    """Patch urllib.request.urlopen to return fake PyPI responses."""

    class FakeResponse:
        def __init__(self, data: dict):
            self._data = json.dumps(data).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(url: str, timeout: int = 0) -> FakeResponse:
        for name, versions in versions_map.items():
            if f"/pypi/{name}/json" in url:
                return FakeResponse(_mock_pypi_response(versions))
        raise DependencyCheckError(f"package not found on PyPI: {url}")

    return patch("urllib.request.urlopen", side_effect=fake_urlopen)


# ---------------------------------------------------------------------------
# Whitespace handling
# ---------------------------------------------------------------------------


def test_whitespace_around_operator(tmp_path: Path) -> None:
    """Requirement with spaces around == should parse and match correctly."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime == 1.24.3\n")
    with _patch_pypi({"onnxruntime": ["1.23.2", "1.24.0", "1.24.3"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


def test_whitespace_around_version_specifier(tmp_path: Path) -> None:
    """Multiple spaces and tabs around operators should be handled."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime   >=   1.20.0\n")
    with _patch_pypi({"onnxruntime": ["1.20.0", "1.23.2", "1.24.3"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


def test_no_space_operator(tmp_path: Path) -> None:
    """Requirement with no spaces around operator should work."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime==1.24.3\n")
    with _patch_pypi({"onnxruntime": ["1.23.2", "1.24.3"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


# ---------------------------------------------------------------------------
# Comments
# ---------------------------------------------------------------------------


def test_full_line_comment_skipped(tmp_path: Path) -> None:
    """Full-line comments should be ignored."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("# onnxruntime==99.0.0\nonnxruntime>=1.20.0\n")
    with _patch_pypi({"onnxruntime": ["1.20.0", "1.23.2"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


def test_inline_comment_stripped(tmp_path: Path) -> None:
    """Inline comments after a requirement should not break parsing."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text(
        "onnxruntime>=1.20.0  # Upper bound blocks non-existent versions\n"
    )
    with _patch_pypi({"onnxruntime": ["1.20.0", "1.23.2"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


def test_blank_lines_skipped(tmp_path: Path) -> None:
    """Blank lines should be ignored."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("\n\nonnxruntime>=1.20.0\n\n")
    with _patch_pypi({"onnxruntime": ["1.20.0"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


# ---------------------------------------------------------------------------
# Similarly named packages
# ---------------------------------------------------------------------------


def test_similarly_named_package_not_matched(tmp_path: Path) -> None:
    """onnxruntime-tools must not be checked against onnxruntime versions."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime==1.23.2\nonnxruntime-tools==1.25.0\n")
    with _patch_pypi(
        {
            "onnxruntime": ["1.20.0", "1.23.2"],
            "onnxruntime-tools": ["1.25.0"],
        }
    ):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


def test_canonicalized_name_matching(tmp_path: Path) -> None:
    """Names with dashes/underscores/case should canonicalize the same."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("ONNXRuntime>=1.20.0\n")
    with _patch_pypi({"onnxruntime": ["1.20.0", "1.23.2"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


# ---------------------------------------------------------------------------
# Missing files
# ---------------------------------------------------------------------------


def test_missing_file_fails(tmp_path: Path) -> None:
    """A missing requirements file must fail the gate."""
    missing = tmp_path / "does-not-exist.txt"
    with pytest.raises(DependencyCheckError, match="not found"):
        _load_requirements(missing)


def test_missing_file_via_main(tmp_path: Path) -> None:
    """main() should return 1 for a missing file."""
    missing = tmp_path / "does-not-exist.txt"
    result = main([str(missing)])
    assert result == 1


def test_missing_default_file_fails(tmp_path: Path, monkeypatch) -> None:
    """A missing default requirements file must fail, not be skipped."""
    missing = tmp_path / "requirements.txt"
    monkeypatch.setattr("check_dependency_compatibility.DEFAULT_PATHS", (missing,))
    assert main([]) == 1


# ---------------------------------------------------------------------------
# Incompatible pins
# ---------------------------------------------------------------------------


def test_nonexistent_version_fails(tmp_path: Path) -> None:
    """A pin to a version that doesn't exist on PyPI must fail."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime==99.0.0\n")
    with _patch_pypi({"onnxruntime": ["1.20.0", "1.23.2", "1.24.3"]}):
        errors = check_requirements([req_file])
    assert len(errors) == 1
    assert "matches no published version" in errors[0]


def test_unbounded_constraint_passes_when_versions_exist(tmp_path: Path) -> None:
    """An unbounded >= constraint passes if any published version satisfies it."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime>=1.20\n")
    with _patch_pypi({"onnxruntime": ["1.20.0", "1.23.2", "1.24.3"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


def test_upper_bound_excluding_all_versions_fails(tmp_path: Path) -> None:
    """A constraint that excludes all published versions must fail."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime>=1.20.0,<1.0\n")
    with _patch_pypi({"onnxruntime": ["1.20.0", "1.23.2"]}):
        errors = check_requirements([req_file])
    assert len(errors) == 1
    assert "matches no published version" in errors[0]


def test_package_not_on_pypi_fails(tmp_path: Path) -> None:
    """A package that doesn't exist on PyPI at all must fail."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("nonexistent-package-xyz>=1.0\n")
    http_404 = urllib.error.HTTPError(
        "https://pypi.org/pypi/nonexistent-package-xyz/json",
        404,
        "Not Found",
        email.message.Message(),
        None,
    )
    with (
        patch("urllib.request.urlopen", side_effect=http_404),
        pytest.raises(DependencyCheckError, match="not found on PyPI"),
    ):
        check_requirements([req_file])


# ---------------------------------------------------------------------------
# Valid constraints
# ---------------------------------------------------------------------------


def test_valid_exact_pin_passes(tmp_path: Path) -> None:
    """A pin to an existing version should pass."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime==1.24.3\n")
    with _patch_pypi({"onnxruntime": ["1.20.0", "1.23.2", "1.24.3"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


def test_valid_range_constraint_passes(tmp_path: Path) -> None:
    """A range constraint that includes published versions should pass."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime>=1.20.0,<2.0\n")
    with _patch_pypi({"onnxruntime": ["1.20.0", "1.23.2", "1.24.3"]}):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


def test_no_specifier_passes(tmp_path: Path) -> None:
    """A requirement with no version specifier should pass."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime\n")
    errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


def test_multiple_requirements_all_valid(tmp_path: Path) -> None:
    """Multiple valid requirements should all pass."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("torch>=2.0.0\nonnxruntime>=1.20.0\nonnx>=1.23.2\n")
    with _patch_pypi(
        {
            "torch": ["2.0.0", "2.1.0"],
            "onnxruntime": ["1.20.0", "1.23.2"],
            "onnx": ["1.23.2", "1.24.0"],
        }
    ):
        errors = check_requirements([req_file])
    assert errors == [], f"unexpected errors: {errors}"


# ---------------------------------------------------------------------------
# Parse errors
# ---------------------------------------------------------------------------


def test_invalid_requirement_syntax_fails(tmp_path: Path) -> None:
    """A malformed requirement line must fail the gate."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime>>=1.20.0\n")
    with pytest.raises(DependencyCheckError, match="failed to parse"):
        _load_requirements(req_file)


def test_parse_error_via_main(tmp_path: Path) -> None:
    """main() should return 1 for a parse error."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime>>=1.20.0\n")
    result = main([str(req_file)])
    assert result == 1


# ---------------------------------------------------------------------------
# Resolution failures
# ---------------------------------------------------------------------------


def test_pypi_network_error_fails(tmp_path: Path) -> None:
    """A network error during PyPI query must fail the gate."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime>=1.20.0\n")
    with (
        patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("timeout"),
        ),
        pytest.raises(DependencyCheckError, match="PyPI query failed"),
    ):
        check_requirements([req_file])


def test_pypi_error_via_main(tmp_path: Path) -> None:
    """main() should return 1 when PyPI query fails."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime>=1.20.0\n")
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("timeout"),
    ):
        result = main([str(req_file)])
    assert result == 1


# ---------------------------------------------------------------------------
# Unit tests for internal functions
# ---------------------------------------------------------------------------


def test_is_satisfiable_with_matching_version() -> None:
    """_is_satisfiable returns True when a version matches."""
    req = Requirement("onnxruntime>=1.20.0")
    available = {Version("1.20.0"), Version("1.23.2")}
    assert _is_satisfiable(req, available) is True


def test_is_satisfiable_with_no_matching_version() -> None:
    """_is_satisfiable returns False when no version matches."""
    req = Requirement("onnxruntime>=99.0.0")
    available = {Version("1.20.0"), Version("1.23.2")}
    assert _is_satisfiable(req, available) is False


def test_is_satisfiable_with_empty_specifier() -> None:
    """_is_satisfiable returns True for requirements with no specifier."""
    req = Requirement("onnxruntime")
    available: set[Version] = set()
    assert _is_satisfiable(req, available) is True


def test_version_cache_prevents_redundant_fetches(tmp_path: Path) -> None:
    """The same package queried twice should only fetch once."""
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("onnxruntime>=1.20.0\nonnxruntime<2.0\n")
    cache: dict[str, set[Version]] = {}
    fetch = MagicMock(side_effect=lambda name: {Version("1.20.0"), Version("1.23.2")})
    with patch("check_dependency_compatibility._fetch_pypi_versions", fetch):
        errors = check_requirements([req_file], version_cache=cache)
    assert errors == [], f"unexpected errors: {errors}"
    assert fetch.call_count == 1
    assert len(cache) == 1


# ---------------------------------------------------------------------------
# Repository files pass the check
# ---------------------------------------------------------------------------


def test_repository_requirements_are_satisfiable() -> None:
    """The actual requirements.txt and requirements-modal.txt must pass."""
    req_txt = ROOT / "requirements.txt"
    req_modal = ROOT / "requirements-modal.txt"
    if not req_txt.exists() or not req_modal.exists():
        pytest.skip("requirements files not found")

    repo_versions: dict[str, set[Version]] = {}
    for path in (req_txt, req_modal):
        for req in _load_requirements(path):
            candidates = repo_versions.setdefault(canonicalize_name(req.name), set())
            candidates.add(Version("999999.0.0"))
            for specifier in req.specifier:
                try:
                    candidates.add(Version(specifier.version))
                except Exception:
                    continue

    fetch = MagicMock(side_effect=lambda name: repo_versions.get(name, set()))
    with patch("check_dependency_compatibility._fetch_pypi_versions", fetch):
        result = main([])
    assert result == 0, "repository requirements failed the compatibility check"
