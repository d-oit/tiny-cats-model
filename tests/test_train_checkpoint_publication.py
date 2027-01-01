"""tests/test_train_checkpoint_publication.py

Recovery guarantees for checkpoint publications in both training paths (issue
#268): the classifier (``train.save_checkpoint``) and the DiT generator
(``train_dit.save_checkpoint``).

Both ``save_checkpoint`` implementations used to finish with ``torch.save``
straight into the live resume path and, on improvement, straight into
``best_<name>.pt``.  A failed write could therefore leave a truncated file
where automatic resume and ONNX export expect a usable model.  These tests pin
the staged-publication contract:

- the payload is written to a unique sibling staging file, flushed, closed and
  only then renamed onto its target with ``os.replace``;
- a failing serializer (partial bytes) or a failing rename removes only the
  staging file, keeps every prior target byte-identical and loadable, and
  propagates the original error with no temp files left behind;
- latest and best stay *independent* publications: when best fails after latest
  landed, latest holds the new epoch while best keeps the previous one;
- improving, non-improving and shutdown saves reload to the expected epoch and
  validation accuracy.

Remote volume commit semantics stay with the Modal wrapper (ADR-024); these
tests only cover local file replacement.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import IO, Any

import pytest
import torch
import torch.nn as nn
from torch.optim import AdamW

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import checkpoint_io
import train_dit
from dit import TinyDiT
from flow_matching import EMA
from safe_checkpoint import load_torch_checkpoint
from train import (
    best_checkpoint_path,
    load_checkpoint,
    resume_best_val_acc,
    save_checkpoint,
)

PARTIAL_BYTES = b"PK\x03\x04 truncated checkpoint"


def _staged_files(directory: Path) -> list[Path]:
    """Staging files a publication must never leave behind."""
    return sorted(path for path in directory.iterdir() if path.name.endswith(".tmp"))


def _partial_serializer(checkpoint: dict[str, Any], handle: IO[bytes]) -> None:
    """Write a few bytes, then fail like a truncated ``torch.save``."""
    handle.write(PARTIAL_BYTES)
    handle.flush()
    raise OSError("simulated disk full during checkpoint serialization")


def _failing_replace(staged: Path, target: Path) -> None:
    """Fail every rename, leaving the caller's targets untouched."""
    raise OSError(f"simulated rename failure: {staged} -> {target}")


def _replace_except(poisoned: Path) -> Callable[[Path, Path], None]:
    """Publish every target but ``poisoned``, whose rename always fails."""

    def _replace(staged: Path, target: Path) -> None:
        if Path(target) == poisoned:
            raise OSError(f"simulated rename failure: {target}")
        os.replace(staged, target)

    return _replace


def _seed(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    path: Path,
    logger: logging.Logger,
) -> tuple[bytes, bytes]:
    """Publish a valid latest (epoch 2) and best (epoch 1), with their bytes."""
    save_checkpoint(
        model,
        optimizer,
        epoch=1,
        val_acc=0.90,
        path=path,
        logger=logger,
        is_best=True,
    )
    save_checkpoint(model, optimizer, epoch=2, val_acc=0.70, path=path, logger=logger)
    return path.read_bytes(), best_checkpoint_path(path).read_bytes()


@pytest.fixture
def tiny_classifier() -> nn.Module:
    """Tiny CPU model: publication is about file replacement, not backbone."""
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))


@pytest.fixture
def optimizer(tiny_classifier: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.Adam(tiny_classifier.parameters(), lr=1e-3)


@pytest.fixture
def checkpoint_path(tmp_path: Path) -> Path:
    return tmp_path / "checkpoint.pt"


@pytest.fixture
def tiny_dit() -> TinyDiT:
    """Tiny CPU generator: publication is about files, not model size."""
    return TinyDiT(
        image_size=8,
        patch_size=4,
        embed_dim=16,
        depth=1,
        num_heads=2,
        num_classes=3,
    )


@pytest.fixture
def dit_optimizer(tiny_dit: TinyDiT) -> torch.optim.Optimizer:
    return AdamW(tiny_dit.parameters(), lr=1e-3)


@pytest.fixture
def dit_ema(tiny_dit: TinyDiT) -> EMA:
    ema = EMA(beta=0.9)
    ema.init(tiny_dit)
    return ema


class TestFailedPublication:
    """A failed publication must keep the last usable checkpoints (#268)."""

    def test_partial_serialization_preserves_latest_and_best(
        self,
        tmp_path: Path,
        checkpoint_path: Path,
        tiny_classifier: nn.Module,
        optimizer: torch.optim.Optimizer,
        test_logger: logging.Logger,
    ) -> None:
        """Bytes written before the failure are never published."""
        latest_before, best_before = _seed(
            tiny_classifier, optimizer, checkpoint_path, test_logger
        )

        with pytest.raises(OSError, match="disk full"):
            save_checkpoint(
                tiny_classifier,
                optimizer,
                epoch=3,
                val_acc=0.99,
                path=checkpoint_path,
                logger=test_logger,
                is_best=True,
                serializer=_partial_serializer,
            )

        assert checkpoint_path.read_bytes() == latest_before
        assert best_checkpoint_path(checkpoint_path).read_bytes() == best_before
        latest = load_torch_checkpoint(checkpoint_path)
        best = load_torch_checkpoint(best_checkpoint_path(checkpoint_path))
        assert latest["epoch"] == 2
        assert latest["val_acc"] == pytest.approx(0.70)
        assert best["epoch"] == 1
        assert best["val_acc"] == pytest.approx(0.90)
        assert "optimizer_state_dict" in latest
        assert _staged_files(tmp_path) == []

    def test_failing_replacement_preserves_latest_and_best(
        self,
        tmp_path: Path,
        checkpoint_path: Path,
        tiny_classifier: nn.Module,
        optimizer: torch.optim.Optimizer,
        test_logger: logging.Logger,
    ) -> None:
        """A complete staging file that cannot be renamed is discarded."""
        latest_before, best_before = _seed(
            tiny_classifier, optimizer, checkpoint_path, test_logger
        )

        with pytest.raises(OSError, match="rename failure"):
            save_checkpoint(
                tiny_classifier,
                optimizer,
                epoch=3,
                val_acc=0.99,
                path=checkpoint_path,
                logger=test_logger,
                is_best=True,
                replace=_failing_replace,
            )

        assert checkpoint_path.read_bytes() == latest_before
        assert best_checkpoint_path(checkpoint_path).read_bytes() == best_before
        assert load_torch_checkpoint(checkpoint_path)["epoch"] == 2
        assert (
            load_torch_checkpoint(best_checkpoint_path(checkpoint_path))["epoch"] == 1
        )
        assert _staged_files(tmp_path) == []

    def test_foreign_staging_file_is_not_removed(
        self,
        tmp_path: Path,
        checkpoint_path: Path,
        tiny_classifier: nn.Module,
        optimizer: torch.optim.Optimizer,
        test_logger: logging.Logger,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Cleanup removes only the staging file this call created."""
        latest_before, best_before = _seed(
            tiny_classifier, optimizer, checkpoint_path, test_logger
        )
        monkeypatch.setattr(
            checkpoint_io.uuid, "uuid4", lambda: SimpleNamespace(hex="fixed")
        )
        foreign = tmp_path / f".{checkpoint_path.name}.{os.getpid()}-fixed.tmp"
        foreign.write_bytes(b"another writer's in-flight checkpoint")

        with pytest.raises(FileExistsError):
            save_checkpoint(
                tiny_classifier,
                optimizer,
                epoch=3,
                val_acc=0.99,
                path=checkpoint_path,
                logger=test_logger,
                is_best=True,
            )

        assert foreign.read_bytes() == b"another writer's in-flight checkpoint"
        assert checkpoint_path.read_bytes() == latest_before
        assert best_checkpoint_path(checkpoint_path).read_bytes() == best_before

    def test_latest_lands_when_best_publication_fails(
        self,
        tmp_path: Path,
        checkpoint_path: Path,
        tiny_classifier: nn.Module,
        optimizer: torch.optim.Optimizer,
        test_logger: logging.Logger,
    ) -> None:
        """Latest and best are independent: latest may succeed, best may not."""
        best_path = best_checkpoint_path(checkpoint_path)
        _seed(tiny_classifier, optimizer, checkpoint_path, test_logger)
        best_before = best_path.read_bytes()

        with pytest.raises(OSError, match="rename failure"):
            save_checkpoint(
                tiny_classifier,
                optimizer,
                epoch=3,
                val_acc=0.99,
                path=checkpoint_path,
                logger=test_logger,
                is_best=True,
                replace=_replace_except(best_path),
            )

        latest = load_torch_checkpoint(checkpoint_path)
        assert latest["epoch"] == 3
        assert latest["val_acc"] == pytest.approx(0.99)
        # The documented partial state: latest moved on, best still previous.
        assert best_path.read_bytes() == best_before
        assert load_torch_checkpoint(best_path)["epoch"] == 1
        assert _staged_files(tmp_path) == []


class TestPublishedCheckpointSelection:
    """Successful saves must reload to the epoch and accuracy they selected."""

    def test_improving_epoch_publishes_latest_and_best(
        self,
        tmp_path: Path,
        checkpoint_path: Path,
        tiny_classifier: nn.Module,
        optimizer: torch.optim.Optimizer,
        test_logger: logging.Logger,
    ) -> None:
        metadata = {"backbone": "resnet18", "num_classes": 2}
        dataset = {"dataset_hash": "sha256:test", "split": None}
        best_path = best_checkpoint_path(checkpoint_path)

        for epoch, val_acc in ((1, 0.60), (2, 0.85)):
            save_checkpoint(
                tiny_classifier,
                optimizer,
                epoch=epoch,
                val_acc=val_acc,
                path=checkpoint_path,
                logger=test_logger,
                is_best=True,
                metadata=metadata,
                dataset=dataset,
            )

        latest = load_torch_checkpoint(checkpoint_path)
        best = load_torch_checkpoint(best_path)
        assert (latest["epoch"], latest["val_acc"]) == (2, pytest.approx(0.85))
        assert (best["epoch"], best["val_acc"]) == (2, pytest.approx(0.85))
        # Contract metadata and dataset provenance survive staged publication.
        assert latest["metadata"] == metadata
        assert latest["dataset"] == dataset
        assert "optimizer_state_dict" in latest
        _, _, start_epoch = load_checkpoint(
            checkpoint_path, tiny_classifier, optimizer, test_logger
        )
        assert start_epoch == 3
        assert _staged_files(tmp_path) == []

    def test_non_improving_epoch_keeps_previous_best(
        self,
        tmp_path: Path,
        checkpoint_path: Path,
        tiny_classifier: nn.Module,
        optimizer: torch.optim.Optimizer,
        test_logger: logging.Logger,
    ) -> None:
        best_path = best_checkpoint_path(checkpoint_path)
        save_checkpoint(
            tiny_classifier,
            optimizer,
            epoch=1,
            val_acc=0.90,
            path=checkpoint_path,
            logger=test_logger,
            is_best=True,
        )
        save_checkpoint(
            tiny_classifier,
            optimizer,
            epoch=2,
            val_acc=0.70,
            path=checkpoint_path,
            logger=test_logger,
        )

        latest = load_torch_checkpoint(checkpoint_path)
        best = load_torch_checkpoint(best_path)
        assert (latest["epoch"], latest["val_acc"]) == (2, pytest.approx(0.70))
        assert (best["epoch"], best["val_acc"]) == (1, pytest.approx(0.90))
        assert resume_best_val_acc(checkpoint_path) == pytest.approx(0.90)
        _, _, start_epoch = load_checkpoint(
            checkpoint_path, tiny_classifier, optimizer, test_logger
        )
        assert start_epoch == 3

    def test_shutdown_save_updates_latest_only(
        self,
        tmp_path: Path,
        checkpoint_path: Path,
        tiny_classifier: nn.Module,
        optimizer: torch.optim.Optimizer,
        test_logger: logging.Logger,
    ) -> None:
        """SIGTERM re-saves the current epoch without re-selecting best."""
        best_path = best_checkpoint_path(checkpoint_path)
        save_checkpoint(
            tiny_classifier,
            optimizer,
            epoch=1,
            val_acc=0.90,
            path=checkpoint_path,
            logger=test_logger,
            is_best=True,
        )
        # The shutdown path calls save_checkpoint again for the same epoch.
        for _ in range(2):
            save_checkpoint(
                tiny_classifier,
                optimizer,
                epoch=2,
                val_acc=0.65,
                path=checkpoint_path,
                logger=test_logger,
            )

        latest = load_torch_checkpoint(checkpoint_path)
        best = load_torch_checkpoint(best_path)
        assert (latest["epoch"], latest["val_acc"]) == (2, pytest.approx(0.65))
        assert (best["epoch"], best["val_acc"]) == (1, pytest.approx(0.90))
        _, _, start_epoch = load_checkpoint(
            checkpoint_path, tiny_classifier, optimizer, test_logger
        )
        assert start_epoch == 3
        assert resume_best_val_acc(checkpoint_path) == pytest.approx(0.90)
        assert _staged_files(tmp_path) == []


class TestDitCheckpointPublication:
    """The DiT path publishes through the same staged helper (issue #268)."""

    def test_successful_save_leaves_no_staging_files(
        self,
        tmp_path: Path,
        tiny_dit: TinyDiT,
        dit_optimizer: torch.optim.Optimizer,
        dit_ema: EMA,
        test_logger: logging.Logger,
    ) -> None:
        path = tmp_path / "dit_model.pt"

        train_dit.save_checkpoint(
            model=tiny_dit,
            optimizer=dit_optimizer,
            ema=dit_ema,
            step=10,
            loss=0.5,
            path=path,
            logger=test_logger,
            is_best=True,
        )

        assert load_torch_checkpoint(path)["step"] == 10
        assert load_torch_checkpoint(best_checkpoint_path(path))["step"] == 10
        assert _staged_files(tmp_path) == []

    def test_failed_serialization_keeps_previous_checkpoint(
        self,
        tmp_path: Path,
        tiny_dit: TinyDiT,
        dit_optimizer: torch.optim.Optimizer,
        dit_ema: EMA,
        test_logger: logging.Logger,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path = tmp_path / "dit_model.pt"
        train_dit.save_checkpoint(
            model=tiny_dit,
            optimizer=dit_optimizer,
            ema=dit_ema,
            step=10,
            loss=0.5,
            path=path,
            logger=test_logger,
        )
        previous = path.read_bytes()

        def truncated(checkpoint: dict[str, Any], handle: IO[bytes]) -> None:
            handle.write(PARTIAL_BYTES)
            handle.flush()
            raise OSError("simulated disk full during checkpoint serialization")

        monkeypatch.setattr(checkpoint_io, "_serialize_checkpoint", truncated)
        with pytest.raises(OSError, match="disk full"):
            train_dit.save_checkpoint(
                model=tiny_dit,
                optimizer=dit_optimizer,
                ema=dit_ema,
                step=20,
                loss=0.4,
                path=path,
                logger=test_logger,
            )

        assert path.read_bytes() == previous
        assert load_torch_checkpoint(path)["step"] == 10
        assert _staged_files(tmp_path) == []

    def test_best_failure_keeps_previous_best_after_latest_lands(
        self,
        tmp_path: Path,
        tiny_dit: TinyDiT,
        dit_optimizer: torch.optim.Optimizer,
        dit_ema: EMA,
        test_logger: logging.Logger,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path = tmp_path / "dit_model.pt"
        best_path = best_checkpoint_path(path)
        train_dit.save_checkpoint(
            model=tiny_dit,
            optimizer=dit_optimizer,
            ema=dit_ema,
            step=10,
            loss=0.5,
            path=path,
            logger=test_logger,
            is_best=True,
        )
        best_previous = best_path.read_bytes()
        real_serialize = checkpoint_io._serialize_checkpoint

        def fail_on_best(checkpoint: dict[str, Any], handle: IO[bytes]) -> None:
            if "best_" in Path(handle.name).name:
                handle.write(PARTIAL_BYTES)
                handle.flush()
                raise OSError("simulated best-checkpoint serialization failure")
            real_serialize(checkpoint, handle)

        monkeypatch.setattr(checkpoint_io, "_serialize_checkpoint", fail_on_best)
        with pytest.raises(OSError, match="best-checkpoint"):
            train_dit.save_checkpoint(
                model=tiny_dit,
                optimizer=dit_optimizer,
                ema=dit_ema,
                step=20,
                loss=0.4,
                path=path,
                logger=test_logger,
                is_best=True,
            )

        # Documented partial state: latest moved on, best stayed loadable.
        assert load_torch_checkpoint(path)["step"] == 20
        assert best_path.read_bytes() == best_previous
        assert load_torch_checkpoint(best_path)["step"] == 10
        assert _staged_files(tmp_path) == []
