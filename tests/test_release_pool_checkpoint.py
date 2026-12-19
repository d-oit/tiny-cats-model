"""Refusal boundaries for building a release from one pool snapshot."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import release_pool_checkpoint as release  # noqa: E402

TARGET = 600_000
EXPERIMENT_ID = "dit-breed-conditioned-v4"


@pytest.fixture
def pool_snapshot() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    pointer = {
        "schema_version": 1,
        "experiment_id": EXPERIMENT_ID,
        "completed_steps": TARGET,
        "step_dir": "step-600000",
        "files": ["dit_model.pt", "training_state.json"],
    }
    state = {
        "experiment_id": EXPERIMENT_ID,
        "completed_steps": TARGET,
        "target_steps": 480_000,
    }
    checkpoint = {
        "step": TARGET,
        "manifest": {"experiment_id": EXPERIMENT_ID},
    }
    return pointer, state, checkpoint


def test_validate_snapshot_accepts_matching_completed_progress(
    pool_snapshot: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    pointer, state, checkpoint = pool_snapshot

    release.validate_snapshot(
        pointer,
        state,
        checkpoint,
        target=TARGET,
        experiment_id=EXPERIMENT_ID,
    )


def test_validate_snapshot_rejects_checkpoint_at_different_step(
    pool_snapshot: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    pointer, state, checkpoint = copy.deepcopy(pool_snapshot)
    checkpoint["step"] = TARGET - 1

    with pytest.raises(ValueError, match=r"checkpoint\.step"):
        release.validate_snapshot(
            pointer,
            state,
            checkpoint,
            target=TARGET,
            experiment_id=EXPERIMENT_ID,
        )


def test_validate_snapshot_rejects_sidecar_at_different_step(
    pool_snapshot: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    pointer, state, checkpoint = copy.deepcopy(pool_snapshot)
    state["completed_steps"] = TARGET - 1

    with pytest.raises(ValueError, match=r"training_state\.completed_steps"):
        release.validate_snapshot(
            pointer,
            state,
            checkpoint,
            target=TARGET,
            experiment_id=EXPERIMENT_ID,
        )


def test_validate_snapshot_rejects_embedded_experiment_mismatch(
    pool_snapshot: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    pointer, state, checkpoint = copy.deepcopy(pool_snapshot)
    checkpoint["manifest"]["experiment_id"] = "another-experiment"

    with pytest.raises(ValueError, match=r"checkpoint\.manifest\.experiment_id"):
        release.validate_snapshot(
            pointer,
            state,
            checkpoint,
            target=TARGET,
            experiment_id=EXPERIMENT_ID,
        )


def test_validate_snapshot_rejects_missing_sidecar() -> None:
    pointer = {
        "experiment_id": EXPERIMENT_ID,
        "completed_steps": TARGET,
        "step_dir": "step-600000",
        "files": ["dit_model.pt", "training_state.json"],
    }
    checkpoint = {"step": TARGET, "manifest": {"experiment_id": EXPERIMENT_ID}}

    with pytest.raises(ValueError, match=r"training_state\.json must be a JSON object"):
        release.validate_snapshot(
            pointer,
            None,  # type: ignore[arg-type]
            checkpoint,
            target=TARGET,
            experiment_id=EXPERIMENT_ID,
        )


def test_validate_snapshot_rejects_missing_required_pointer_filename(
    pool_snapshot: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    pointer, state, checkpoint = copy.deepcopy(pool_snapshot)
    pointer["files"].remove("training_state.json")

    with pytest.raises(ValueError, match=r"pointer\.files is missing required names"):
        release.validate_snapshot(
            pointer,
            state,
            checkpoint,
            target=TARGET,
            experiment_id=EXPERIMENT_ID,
        )


class TestReleaseReadiness:
    """The preflight is read-only and refuses a target main has passed."""

    def test_target_ahead_of_main_is_ready(self) -> None:
        readiness = release.check_release_readiness(
            target=TARGET,
            experiment_id=EXPERIMENT_ID,
            source_revision="a" * 40,
            main_step=540_000,
        )

        assert readiness["ready"] is True
        assert readiness["reasons"] == []

    def test_target_passed_by_main_is_blocked(self) -> None:
        """Target 600000 with main at 615000 must not publish or rewind."""
        readiness = release.check_release_readiness(
            target=TARGET,
            experiment_id=EXPERIMENT_ID,
            source_revision="a" * 40,
            main_step=615_000,
        )

        assert readiness["ready"] is False
        assert "615000" in readiness["reasons"][0]
        assert "rewind" in readiness["reasons"][0]

    def test_missing_main_pointer_is_reported_but_ready(self) -> None:
        readiness = release.check_release_readiness(
            target=TARGET,
            experiment_id=EXPERIMENT_ID,
            source_revision="a" * 40,
            main_step=None,
        )

        assert readiness["ready"] is True
        assert readiness["warnings"]

    def test_main_step_reads_the_pointer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import huggingface_hub

        pointer = tmp_path / "manifest.json"
        pointer.write_text(
            json.dumps({"completed_steps": 615_000, "step_dir": "step-615000"})
        )
        monkeypatch.setattr(
            huggingface_hub, "hf_hub_download", lambda **_: str(pointer)
        )

        assert release.read_main_step(token="t", experiment_id=EXPERIMENT_ID) == 615_000

    def test_missing_pointer_on_main_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import huggingface_hub

        def missing(**_):
            raise RuntimeError("404 Client Error: EntryNotFoundError")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", missing)

        assert release.read_main_step(token="t", experiment_id=EXPERIMENT_ID) is None

    def test_malformed_pointer_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import huggingface_hub

        pointer = tmp_path / "manifest.json"
        pointer.write_text(json.dumps({"step_dir": "step-1"}))
        monkeypatch.setattr(
            huggingface_hub, "hf_hub_download", lambda **_: str(pointer)
        )

        with pytest.raises(ValueError, match="completed_steps"):
            release.read_main_step(token="t", experiment_id=EXPERIMENT_ID)

    def test_preflight_only_makes_no_downloads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HF_TOKEN", "t")
        monkeypatch.setattr(
            release, "resolve_source_revision", lambda *a, **k: "a" * 40
        )
        monkeypatch.setattr(release, "read_main_step", lambda **k: 615_000)
        monkeypatch.setattr(
            release,
            "_load_source",
            lambda *a, **k: pytest.fail("preflight must not download"),
        )

        outputs = tmp_path / "outputs"
        assert (
            release.main(
                ["--target", str(TARGET), "--outputs", str(outputs), "--preflight-only"]
            )
            == 1
        )
        assert not any(outputs.iterdir())


@pytest.mark.parametrize(
    "step_dir", ["../step-600000", "step-599999", "step-600000/.."]
)
def test_validate_snapshot_rejects_traversal_or_wrong_step_directory(
    pool_snapshot: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
    step_dir: str,
) -> None:
    pointer, state, checkpoint = copy.deepcopy(pool_snapshot)
    pointer["step_dir"] = step_dir

    with pytest.raises(ValueError, match=r"pointer\.step_dir"):
        release.validate_snapshot(
            pointer,
            state,
            checkpoint,
            target=TARGET,
            experiment_id=EXPERIMENT_ID,
        )
