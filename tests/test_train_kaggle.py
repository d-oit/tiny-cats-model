"""tests/test_train_kaggle.py

The shared backstop tests cover recovery between push boundaries and safe
no-op behavior at a boundary or without training state. Kaggle-specific data
preparation (`--force-download` fingerprint parity) stays in `train_kaggle`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import train_kaggle

import slice_runtime


def _write_state(checkpoint_dir: Path, completed: int) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / "training_state.json").write_text(
        json.dumps({"completed_steps": completed, "experiment_id": "exp"})
    )
    for name in ("dit_model.pt", "dit_model_ema.pt"):
        (checkpoint_dir / name).write_bytes(b"ckpt")


def test_pushes_when_the_run_ended_between_intervals(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[dict] = []

    def fake_push(**kwargs: object) -> bool:
        calls.append(kwargs)
        return True

    import gpu_pool

    monkeypatch.setattr(gpu_pool, "push_checkpoint_to_hub", fake_push)
    _write_state(tmp_path, completed=531_238)

    slice_runtime.push_progress_backstop(
        checkpoint_dir=tmp_path,
        hub_repo="d-oit/tiny-cats-model",
        experiment_id="dit-breed-conditioned-v4",
        hub_push_interval=5_000,
    )

    assert len(calls) == 2  # model + EMA
    assert calls[0]["completed_steps"] == 531_238
    assert calls[0]["experiment_id"] == "dit-breed-conditioned-v4"
    assert calls[0]["training_state_path"] == tmp_path / "training_state.json"


def test_skips_when_the_run_ended_on_a_push_boundary(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[dict] = []

    import gpu_pool

    monkeypatch.setattr(
        gpu_pool, "push_checkpoint_to_hub", lambda **kwargs: calls.append(kwargs)
    )
    _write_state(tmp_path, completed=530_000)

    slice_runtime.push_progress_backstop(
        checkpoint_dir=tmp_path,
        hub_repo="d-oit/tiny-cats-model",
        experiment_id="dit-breed-conditioned-v4",
        hub_push_interval=5_000,
    )

    assert calls == []  # the trainer already pushed this exact step


def test_missing_state_is_not_fatal(tmp_path: Path, monkeypatch) -> None:
    import gpu_pool

    monkeypatch.setattr(
        gpu_pool, "push_checkpoint_to_hub", lambda **kwargs: pytest_fail()
    )

    slice_runtime.push_progress_backstop(
        checkpoint_dir=tmp_path,
        hub_repo="d-oit/tiny-cats-model",
        experiment_id="dit-breed-conditioned-v4",
        hub_push_interval=5_000,
    )


def test_failed_push_reports_failed_outcome(tmp_path: Path, monkeypatch) -> None:
    """A False return from push_checkpoint_to_hub is a failure, not a push."""
    import gpu_pool

    monkeypatch.setattr(gpu_pool, "push_checkpoint_to_hub", lambda **kwargs: False)
    _write_state(tmp_path, completed=531_238)

    assert (
        slice_runtime.push_progress_backstop(
            checkpoint_dir=tmp_path,
            hub_repo="d-oit/tiny-cats-model",
            experiment_id="dit-breed-conditioned-v4",
            hub_push_interval=5_000,
        )
        == "failed"
    )


def test_force_download_discards_a_stale_staged_copy(
    tmp_path: Path, monkeypatch
) -> None:
    """A leftover /kaggle/working copy must not survive --force-download.

    Kaggle persists the working directory across kernel versions; a copy from
    an earlier mounted-dataset run previously short-circuited the download and
    gave the slice a different dataset identity (step-540000, 2026-11-02).
    """
    data_dir = tmp_path / "cats-data"
    (data_dir / "cat").mkdir(parents=True)
    stale = data_dir / "cat" / "Abyssinian_1.jpg"
    stale.write_bytes(b"stale")
    calls = 0
    timeouts: list[float] = []

    def fake_run(_command: list[str], **kwargs: object) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        timeouts.append(kwargs["timeout"])  # type: ignore[arg-type]
        assert not stale.exists(), "stale data must be gone before downloading"
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    # ``prepare_kaggle_data`` imports subprocess inside the function, so the
    # module attribute is the seam.
    monkeypatch.setattr(subprocess, "run", fake_run)

    assert train_kaggle.prepare_kaggle_data(data_dir, force_download=True) is True
    assert calls == 1
    assert timeouts == [train_kaggle.KAGGLE_DATA_PREP_TIMEOUT_SECONDS]


def test_existing_data_is_reused_without_force_download(
    tmp_path: Path, monkeypatch
) -> None:
    data_dir = tmp_path / "cats-data"
    data_dir.mkdir()
    (data_dir / "cat.jpg").write_bytes(b"x")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest_fail())

    assert train_kaggle.prepare_kaggle_data(data_dir, force_download=False) is True


def pytest_fail() -> bool:  # pragma: no cover - only reached on regression
    raise AssertionError("no push/subprocess expected in this path")


class TestHubProgressGate:
    """issue #231: a silent end-of-run push failure must fail the session."""

    @staticmethod
    def _write_state(checkpoint_dir: Path, completed: int, converged: bool) -> None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        document = {"completed_steps": completed, "experiment_id": "exp"}
        if converged:
            document["converged"] = True
        (checkpoint_dir / "training_state.json").write_text(json.dumps(document))

    def _pointer(self, monkeypatch, completed: int) -> None:
        import gpu_pool

        monkeypatch.setattr(
            gpu_pool,
            "fetch_pool_pointer",
            lambda *a, **k: {"completed_steps": completed},
        )

    def test_fails_when_the_push_never_reached_the_hub(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        # Trained to 663,500 but the Hub pointer is stuck at 660,000: the
        # exact zero-progress stall of issue #231.
        self._write_state(tmp_path, completed=663_500, converged=False)
        self._pointer(monkeypatch, completed=660_000)

        with pytest.raises(RuntimeError, match="never reached the Hub"):
            slice_runtime.verify_hub_progress(
                checkpoint_dir=tmp_path,
                hub_repo="d-oit/tiny-cats-model",
                experiment_id="dit-breed-conditioned-v4",
                target_steps=675_000,
                previous_steps=660_000,
            )

    def test_fails_when_the_resume_trained_nothing(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        self._write_state(tmp_path, completed=660_000, converged=False)
        self._pointer(monkeypatch, completed=660_000)

        with pytest.raises(RuntimeError, match="trained nothing"):
            slice_runtime.verify_hub_progress(
                checkpoint_dir=tmp_path,
                hub_repo="d-oit/tiny-cats-model",
                experiment_id="dit-breed-conditioned-v4",
                target_steps=675_000,
                previous_steps=660_000,
            )

    def test_partial_progress_that_was_pushed_verifies(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        # Short of the target is fine (the CI gates reaching it) as long as
        # the pointer moved past where the session started.
        self._write_state(tmp_path, completed=663_500, converged=False)
        self._pointer(monkeypatch, completed=663_500)

        assert (
            slice_runtime.verify_hub_progress(
                checkpoint_dir=tmp_path,
                hub_repo="d-oit/tiny-cats-model",
                experiment_id="dit-breed-conditioned-v4",
                target_steps=675_000,
                previous_steps=660_000,
            )
            == "verified"
        )

    def test_converged_short_of_target_verifies(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        self._write_state(tmp_path, completed=660_000, converged=True)
        self._pointer(monkeypatch, completed=660_000)

        assert (
            slice_runtime.verify_hub_progress(
                checkpoint_dir=tmp_path,
                hub_repo="d-oit/tiny-cats-model",
                experiment_id="dit-breed-conditioned-v4",
                target_steps=675_000,
                previous_steps=660_000,
            )
            == "verified"
        )

    def test_missing_state_is_not_fatal(self, tmp_path: Path, monkeypatch) -> None:
        import gpu_pool

        monkeypatch.setattr(
            gpu_pool, "fetch_pool_pointer", lambda *a, **k: pytest_fail()
        )

        assert (
            slice_runtime.verify_hub_progress(
                checkpoint_dir=tmp_path,
                hub_repo="d-oit/tiny-cats-model",
                experiment_id="dit-breed-conditioned-v4",
                target_steps=675_000,
                previous_steps=660_000,
            )
            == "skipped"
        )

    def test_unreadable_pointer_is_not_fatal(self, tmp_path: Path, monkeypatch) -> None:
        import gpu_pool

        def boom(*args: object, **kwargs: object) -> dict:
            raise RuntimeError("hub down")

        monkeypatch.setattr(gpu_pool, "fetch_pool_pointer", boom)
        self._write_state(tmp_path, completed=663_500, converged=False)

        assert (
            slice_runtime.verify_hub_progress(
                checkpoint_dir=tmp_path,
                hub_repo="d-oit/tiny-cats-model",
                experiment_id="dit-breed-conditioned-v4",
                target_steps=675_000,
                previous_steps=660_000,
            )
            == "unavailable"
        )

    def test_pointer_without_completed_steps_is_not_fatal(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import gpu_pool

        monkeypatch.setattr(gpu_pool, "fetch_pool_pointer", lambda *a, **k: {})
        self._write_state(tmp_path, completed=663_500, converged=False)

        assert (
            slice_runtime.verify_hub_progress(
                checkpoint_dir=tmp_path,
                hub_repo="d-oit/tiny-cats-model",
                experiment_id="dit-breed-conditioned-v4",
                target_steps=675_000,
                previous_steps=660_000,
            )
            == "unavailable"
        )


class TestFinallyGate:
    """The post-run gate must key off training success, not exc_info state."""

    @staticmethod
    def _patch_common(monkeypatch, tmp_path: Path) -> None:
        import gpu_pool

        monkeypatch.setattr(sys, "argv", ["train_kaggle.py"])
        monkeypatch.setattr(
            train_kaggle,
            "detect_kaggle_environment",
            lambda: {
                "is_kaggle": False,
                "gpu_name": "none",
                "gpu_memory_gb": 0.0,
                "internet_enabled": False,
                "session_limit_hours": 0.0,
                "has_gpu": False,
            },
        )
        monkeypatch.setattr(
            train_kaggle,
            "setup_kaggle_dirs",
            lambda: (tmp_path / "data", tmp_path / "ckpt"),
        )
        monkeypatch.setattr(train_kaggle, "prepare_kaggle_data", lambda *a, **k: True)
        monkeypatch.setattr(gpu_pool, "fetch_pool_pointer", lambda *a, **k: None)

    @staticmethod
    def _fake_train_dit(monkeypatch, behavior) -> None:
        fake_dit = ModuleType("train_dit")
        fake_dit.train_dit_local = behavior  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "train_dit", fake_dit)

    def test_failed_training_keeps_its_exit_code(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        verify_calls: list[dict] = []
        self._patch_common(monkeypatch, tmp_path)
        monkeypatch.setattr(
            train_kaggle,
            "verify_hub_progress",
            lambda **kwargs: verify_calls.append(kwargs) or "verified",
        )

        def boom(**kwargs: object) -> float:
            raise RuntimeError("training exploded")

        self._fake_train_dit(monkeypatch, boom)

        assert train_kaggle.main() == 1
        assert verify_calls == []

    def test_interrupted_training_keeps_its_exit_code(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        verify_calls: list[dict] = []
        self._patch_common(monkeypatch, tmp_path)
        monkeypatch.setattr(
            train_kaggle,
            "verify_hub_progress",
            lambda **kwargs: verify_calls.append(kwargs) or "verified",
        )

        def interrupt(**kwargs: object) -> float:
            raise KeyboardInterrupt

        self._fake_train_dit(monkeypatch, interrupt)

        assert train_kaggle.main() == 130
        assert verify_calls == []

    def test_successful_training_runs_the_gate(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        verify_calls: list[dict] = []
        self._patch_common(monkeypatch, tmp_path)
        monkeypatch.setattr(
            train_kaggle,
            "verify_hub_progress",
            lambda **kwargs: verify_calls.append(kwargs) or "verified",
        )
        self._fake_train_dit(monkeypatch, lambda **kwargs: 1.5)

        assert train_kaggle.main() == 0
        assert len(verify_calls) == 1
        assert verify_calls[0]["target_steps"] == 30_000
