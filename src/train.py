"""src/train.py

Training entrypoint for the cats classifier.

Features:
- Error handling with retry logic
- Structured logging (console + file)
- Mixed precision training (AMP)
- Gradient clipping
- Memory management (GC, CUDA cache)
- Learning rate warmup
- Checkpoint recovery
- Modal GPU training with optimizations (ADR-022 to ADR-025)

Usage:
    python src/train.py data/cats
    python src/train.py data/cats --epochs 20 --batch-size 64 --backbone resnet34

Modal GPU training:
    modal run src/train.py data/cats
    modal run src/train.py --epochs 20 --batch-size 64 --backbone resnet34
"""

from __future__ import annotations

import argparse
import gc
import logging
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from contextlib import nullcontext, suppress
from datetime import datetime
from pathlib import Path
from typing import IO, Any

import modal
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

# Optional auth utilities import (for enhanced error handling)
try:
    from auth_utils import AuthenticationError, require_modal_auth, setup_auth_logging

    AUTH_UTILS_AVAILABLE = True
except ImportError:
    AUTH_UTILS_AVAILABLE = False

    # Fallback for Modal container
    class AuthenticationError(Exception):  # type: ignore
        def __init__(self, message: str, token_type: str | None = None):
            self.message = message
            self.token_type = token_type
            super().__init__(self.message)

    def require_modal_auth():  # type: ignore
        pass

    def setup_auth_logging(level=None):  # type: ignore
        import logging

        return logging.getLogger("cats_classifier")


# Optional experiment tracker import
try:
    from experiment_tracker import ExperimentTracker
except ImportError:
    # Fallback simple tracker (ADR-042)
    class ExperimentTracker:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            pass

        def start_run(self, *args, **kwargs):
            return None

        def log_params(self, *args, **kwargs):
            pass

        def log_metrics(self, *args, **kwargs):
            pass

        def log_model(self, *args, **kwargs):
            pass

        def log_artifact(self, *args, **kwargs):
            pass

        def end_run(self, *args, **kwargs):
            pass

        def close(self):
            pass


# Configure logging
def setup_logging(log_file: str | None = None) -> logging.Logger:
    """Setup logging with console and optional file handlers.

    Args:
        log_file: Optional path to log file.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger("cats_classifier")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train cats classifier",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        dest="data_dir",
        type=str,
        required=True,
        help="Path to dataset root (ImageFolder format)",
    )
    parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs"
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet18",
        help="Model backbone",
        choices=["resnet18", "resnet34", "resnet50", "mobilenet_v3_small"],
    )
    parser.add_argument(
        "--output", type=str, default="cats_model.pt", help="Output checkpoint path"
    )
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument(
        "--no-pretrained", action="store_true", help="Disable pretrained weights"
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Enable automatic mixed precision training",
    )
    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=1.0,
        help="Max gradient norm for clipping (0 to disable)",
    )
    parser.add_argument(
        "--warmup-epochs", type=int, default=2, help="Number of LR warmup epochs"
    )
    parser.add_argument(
        "--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--log-file", type=str, default=None, help="Path to log file (optional)"
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=1,
        help="Checkpoint save interval in epochs",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--split-manifest",
        type=str,
        default=None,
        help="Persisted deterministic split manifest",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log_gpu_memory(logger: logging.Logger, prefix: str = "") -> None:
    """Log GPU memory usage if CUDA is available."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024**2)
        reserved = torch.cuda.memory_reserved() / (1024**2)
        logger.info(
            f"{prefix}GPU Memory: {allocated:.1f}MB allocated, "
            f"{reserved:.1f}MB reserved"
        )


def cleanup_memory() -> None:
    """Clean up GPU and CPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class TrainingError(Exception):
    """Custom exception for training errors."""

    pass


class DataLoadError(Exception):
    """Custom exception for data loading errors."""

    pass


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
    scaler: torch.cuda.amp.GradScaler | None = None,
    gradient_clip: float = 1.0,
    grad_accum_steps: int = 1,
) -> tuple[float, float]:
    """Run one training epoch with mixed precision and gradient clipping."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad()

    for batch_idx, (xb, yb) in enumerate(loader):
        try:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)

            context = torch.amp.autocast("cuda") if scaler else nullcontext()
            with context:
                pred = model(xb)
                loss = loss_fn(pred, yb) / grad_accum_steps

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (batch_idx + 1) % grad_accum_steps == 0:
                if scaler:
                    if gradient_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), gradient_clip
                        )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), gradient_clip
                        )
                    optimizer.step()
                optimizer.zero_grad()

            with torch.no_grad():
                total_loss += loss.item() * xb.size(0) * grad_accum_steps
                correct += (pred.argmax(dim=1) == yb).sum().item()
                total += xb.size(0)

            if (batch_idx + 1) % 10 == 0:
                logger.info(
                    f"  Epoch {epoch} | Batch {batch_idx + 1}/{len(loader)} | "
                    f"Loss: {loss.item() * grad_accum_steps:.6e}"
                )

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.warning(f"OOM at batch {batch_idx}, clearing cache...")
                cleanup_memory()
                continue
            raise

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    logger: logging.Logger,
) -> tuple[float, float]:
    """Run validation with memory cleanup."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    try:
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = (
                    xb.to(device, non_blocking=True),
                    yb.to(device, non_blocking=True),
                )
                pred = model(xb)
                loss = loss_fn(pred, yb)
                total_loss += loss.item() * xb.size(0)
                correct += (pred.argmax(dim=1) == yb).sum().item()
                total += xb.size(0)

        return total_loss / max(total, 1), correct / max(total, 1)

    finally:
        cleanup_memory()
        log_gpu_memory(logger, prefix="After validation | ")


def best_checkpoint_path(path: str | Path) -> Path:
    """Return the sibling path holding the best-validation checkpoint."""
    path = Path(path)
    return path.parent / f"best_{path.name}"


def resume_best_val_acc(path: str | Path) -> float | None:
    """Best validation accuracy to resume from, or None when unknown.

    The latest checkpoint only holds the last epoch's accuracy, so resuming
    from it would treat a worse epoch as the new maximum. Prefer the separate
    best checkpoint; fall back to the latest for runs that predate it.
    """
    path = Path(path)
    best_path = best_checkpoint_path(path)
    source = best_path if best_path.exists() else path
    if not source.exists():
        return None
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    value = checkpoint.get("val_acc")
    return float(value) if value is not None else None


CheckpointSerializer = Callable[[dict[str, Any], IO[bytes]], None]
CheckpointReplacer = Callable[[Path, Path], None]


def _serialize_checkpoint(checkpoint: dict[str, Any], handle: IO[bytes]) -> None:
    """Write a checkpoint into an open staging handle and make it durable."""
    torch.save(checkpoint, handle)
    handle.flush()
    os.fsync(handle.fileno())


def publish_checkpoint(
    checkpoint: dict[str, Any],
    path: str | Path,
    serializer: CheckpointSerializer | None = None,
    replace: CheckpointReplacer | None = None,
) -> Path:
    """Publish ``checkpoint`` atomically at ``path``; never leave a partial file.

    ``torch.save`` used to write straight into the live resume path, so an
    interrupted or failed write could leave a truncated file where automatic
    resume and ONNX export expect a usable model (issue #268).  The payload is
    now serialized into a *unique sibling* staging file, flushed and closed,
    and only then renamed onto ``path`` with :func:`os.replace`.  Readers see
    either the previous checkpoint or the complete new one, never a partial
    write.

    On any failure the staging file this call created is removed and the
    original error is propagated, so whatever was previously at ``path`` stays
    byte-identical and loadable.  Remote volume commits stay with the Modal
    wrapper (ADR-024): this helper replaces a local file and knows nothing
    about volumes.

    Args:
        checkpoint: Checkpoint payload to serialize.
        path: Live checkpoint path to publish.
        serializer: Staging writer override; tests inject partial-write failures.
        replace: Publication override; tests inject rename failures.

    Returns:
        The published path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.parent / f".{path.name}.{os.getpid()}-{uuid.uuid4().hex}.tmp"
    created = False
    try:
        with open(staged, "xb") as handle:
            created = True
            (serializer or _serialize_checkpoint)(checkpoint, handle)
        (replace or os.replace)(staged, path)
    except BaseException:
        # Only the staging copy this call created is ours to remove, and
        # cleanup must never mask the publication error being re-raised.
        if created:
            with suppress(OSError):
                staged.unlink(missing_ok=True)
        raise
    return path


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_acc: float,
    path: str | Path,
    logger: logging.Logger,
    is_best: bool = False,
    metadata: dict[str, Any] | None = None,
    dataset: dict[str, Any] | None = None,
    serializer: CheckpointSerializer | None = None,
    replace: CheckpointReplacer | None = None,
) -> None:
    """Save model state with its classifier contract and dataset provenance.

    The latest checkpoint and ``best_<name>.pt`` are *independent*
    publications, latest first.  If the latest lands and the best write then
    fails, the possible state is: latest holds this epoch, best still holds the
    previous best.  The failure propagates so no caller believes both landed;
    callers must never swallow it.  Failures never leave a truncated file at
    either path (issue #268).

    Args:
        model: Model to snapshot.
        optimizer: Optimizer whose state is saved for exact resume.
        epoch: Completed epoch recorded in the checkpoint.
        val_acc: Validation accuracy used for best-checkpoint selection.
        path: Live resume checkpoint path.
        logger: Logger instance.
        is_best: Whether this epoch is the best so far, so it is also
            published as ``best_<name>.pt``.
        metadata: Classifier contract metadata.
        dataset: Dataset provenance.
        serializer: Staging writer override; tests inject failures.
        replace: Publication override; tests inject rename failures.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_acc": val_acc,
        "timestamp": datetime.now().isoformat(),
    }
    if metadata is not None:
        checkpoint["metadata"] = metadata
    if dataset is not None:
        checkpoint["dataset"] = dataset
    publish_checkpoint(checkpoint, path, serializer=serializer, replace=replace)
    logger.info(f"Saved checkpoint to {path} (val_acc={val_acc:.4f})")
    if is_best:
        best_path = best_checkpoint_path(path)
        publish_checkpoint(
            checkpoint, best_path, serializer=serializer, replace=replace
        )
        logger.info(f"Saved best model to {best_path}")


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    logger: logging.Logger | None = None,
) -> tuple[nn.Module, torch.optim.Optimizer | None, int]:
    """Load a checkpoint for resume training using safe deserialization."""
    from safe_checkpoint import load_torch_checkpoint

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = load_torch_checkpoint(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint.get("epoch", 0) + 1
    if logger:
        logger.info(f"Loaded checkpoint from {path} (epoch {start_epoch - 1})")
    return model, optimizer, start_epoch


# =============================================================================
# Modal Configuration (ADR-022, ADR-023, ADR-024, ADR-025)
# =============================================================================

app = modal.App("tiny-cats-model")

# Volume definitions (ADR-024: organized storage with explicit commits)
volume_outputs = modal.Volume.from_name("cats-model-outputs", create_if_missing=True)
volume_data = modal.Volume.from_name("cats-dataset", create_if_missing=True)

# Optimized container image (ADR-022: fast builds with uv_pip_install)
# Download scripts added for dataset download fallback (ADR-031)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("wget", "tar", "curl", "git")
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",  # Faster HuggingFace downloads
            "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512",  # Memory optimization
            # ADR-068: the entrypoint is hydrated from /root, so image
            # copies under /app must be importable without cwd.
            "PYTHONPATH": "/app",
        }
    )
    .uv_pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "pillow==11.0.0",
        "tqdm==4.67.1",
        "onnx==1.17.0",
        "onnxruntime==1.20.0",
    )
    # ADR-068: mount the whole package, not a hand-maintained whitelist. Both
    # sides of this merge proved the whitelist drifts: main added
    # safe_checkpoint/model_contract/dataset_manifest/preprocessing/splits by
    # hand, and this branch had already been broken by two of them.
    .add_local_dir("src", "/app", ignore=["__pycache__", "*.pyc"])
    .add_local_file("data/download.py", "/app/data/download.py")
    .add_local_file("data/download.sh", "/app/data/download.sh")
)


@app.cls(
    image=image,
    volumes={
        "/outputs": volume_outputs,
        "/data": volume_data,
    },
    gpu="T4",
    timeout=3600,
    retries=modal.Retries(
        max_retries=3,
        backoff_coefficient=2.0,
        initial_delay=10.0,
        max_delay=60.0,
    ),
    scaledown_window=300,  # ADR-057: keep container warm 5 min for retries
)
class ClassifierTrainer:
    """Modal container class for classifier GPU training (ADR-025, ADR-057).

    Uses @modal.enter() for one-time container initialization instead of
    calling _initialize_container() inside the function body.
    """

    @modal.enter()
    def enter(self):
        """One-time container init: paths, heavy imports, CUDA warm-up (ADR-025)."""
        sys.path.insert(0, "/app")
        os.chdir("/app")

        # Pre-import heavy modules
        # Warm up CUDA
        import torch
        import torchvision  # noqa: F401

        if torch.cuda.is_available():
            _ = torch.zeros(1).cuda()
            dummy_input = torch.randn(1, 3, 32, 32).cuda()
            dummy_conv = torch.nn.Conv2d(3, 16, 3).cuda()
            _ = dummy_conv(dummy_input)
            del dummy_input, dummy_conv
            torch.cuda.empty_cache()

    @modal.method()
    def train(
        self,
        data_dir: str = "/data/cats",
        epochs: int = 10,
        batch_size: int = 32,
        lr: float = 1e-4,
        backbone: str = "resnet18",
        output: str | None = None,
        num_workers: int = 0,
        pretrained: bool = True,
        mixed_precision: bool = True,
        gradient_clip: float = 1.0,
        warmup_epochs: int = 2,
        split_manifest: str | None = None,
    ) -> dict[str, Any]:
        """Run classifier training (was train_on_gpu, now ClassifierTrainer.train).

        Container is already initialized by @modal.enter() — no
        explicit _initialize_container() call needed.

        Returns:
            Dictionary with training status and output path.

        Raises:
            AuthenticationError: If Modal authentication fails
        """
        # Setup logging first for auth validation
        preflight_logger = setup_auth_logging(level=logging.INFO)

        # Validate Modal authentication before starting training
        preflight_logger.info("=" * 60)
        preflight_logger.info("MODAL TRAINING - PRE-FLIGHT CHECKS")
        preflight_logger.info("=" * 60)

        try:
            require_modal_auth()
            preflight_logger.info("✅ Modal authentication validated")
        except AuthenticationError as e:
            preflight_logger.error(f"❌ {e.message}")
            preflight_logger.error("")
            preflight_logger.error("To fix this:")
            preflight_logger.error(
                "  1. Run 'modal token new' to authenticate (Modal 1.0+)"
            )
            preflight_logger.error("  2. Verify with: modal token info")
            preflight_logger.error(
                "  3. For GitHub Actions, ensure MODAL_TOKEN_ID and MODAL_TOKEN_SECRET are set"
            )
            preflight_logger.error("")
            preflight_logger.error("See: https://modal.com/docs/reference/cli/token")
            preflight_logger.error(
                "See AGENTS.md or agents-docs/auth-troubleshooting.md for help"
            )
            raise

        # Container is already initialized by @modal.enter()

        # Use a stable (non-dated) checkpoint directory so Modal retries and
        # manually re-triggered runs can find and resume prior progress.
        checkpoint_dir = "/outputs/checkpoints/classifier/current"
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

        # Stable output path enables resume across retries
        output = output or f"{checkpoint_dir}/cats_model.pt"
        log_file = f"{checkpoint_dir}/training.log"

        # Setup logging
        logger = setup_logging(log_file)
        logger.info("Starting Modal GPU training")
        logger.info(
            f"Configuration: data_dir={data_dir}, epochs={epochs}, batch_size={batch_size}"
        )

        try:
            # Check dataset cache (ADR-024: dataset caching in volume)
            if not Path(data_dir).exists() or not list(Path(data_dir).iterdir()):
                logger.info("Dataset not found, downloading...")
                Path("/data").mkdir(parents=True, exist_ok=True)

                result = subprocess.run(
                    ["python", "data/download.py"],
                    cwd="/app",
                    env={**os.environ, "DATA_DIR": "/data", "CATS_DIR": "/data/cats"},
                    capture_output=True,
                    text=True,
                    timeout=600,
                )

                if result.returncode != 0:
                    logger.warning(f"Python download failed: {result.stderr}")
                    logger.info("Trying bash download script...")
                    subprocess.run(
                        ["bash", "data/download.sh"],
                        cwd="/app",
                        env={
                            **os.environ,
                            "DATA_DIR": "/data",
                            "CATS_DIR": "/data/cats",
                        },
                        check=True,
                        capture_output=True,
                        text=True,
                    )

                logger.info("Dataset downloaded successfully")

            # Copy the dataset from the mounted Volume to container-local disk
            # so training is not bottlenecked by network-backed volume I/O
            # (with num_workers=0 the original loop was ~10s/batch on the
            # volume; locally it becomes a few-second compute-bound epoch).
            if data_dir == "/data/cats":
                import shutil

                local_data_dir = "/tmp/cats"
                if not Path(local_data_dir).exists() or not list(
                    Path(local_data_dir).iterdir()
                ):
                    logger.info("Copying dataset from volume to local disk...")
                    shutil.copytree(data_dir, local_data_dir)
                data_dir = local_data_dir
                logger.info(f"Training on local dataset at {data_dir}")

            # Train with error handling
            val_acc = train(
                data_dir=data_dir,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                backbone=backbone,
                output=output,
                num_workers=num_workers,
                pretrained=pretrained,
                mixed_precision=mixed_precision,
                gradient_clip=gradient_clip,
                warmup_epochs=warmup_epochs,
                log_file=log_file,
                logger=logger,
                split_manifest=split_manifest,
            )

            # Export to ONNX and Quantize (Issue #63)
            logger.info("Exporting to ONNX...")
            try:
                from export_onnx import export_onnx
                from optimize_onnx import optimize_onnx

                onnx_path = "/outputs/cats_classifier.onnx"
                quant_dir = "/outputs"

                # Selection and publication use the best-validation weights,
                # never the latest epoch's resume checkpoint.
                best_path = best_checkpoint_path(output)
                selected = best_path if best_path.exists() else Path(output)
                if not best_path.exists():
                    logger.warning(
                        f"{best_path} missing; exporting the latest checkpoint"
                    )
                export_onnx(checkpoint_path=str(selected), output_path=onnx_path)
                logger.info(f"✅ Exported {selected} to {onnx_path}")

                logger.info("Quantizing ONNX model...")
                optimize_onnx(
                    model_path=onnx_path,
                    output_dir=quant_dir,
                    method="dynamic",
                    model_type="classifier",
                )
                logger.info(
                    f"✅ Quantized model saved to {quant_dir}/cats_quantized.onnx"
                )

                # Copy best .pt to root for easier CI download
                import shutil

                shutil.copy2(selected, "/outputs/best_cats_model.pt")
                logger.info(f"✅ Copied {selected} to /outputs/best_cats_model.pt")

            except Exception as e:
                logger.warning(f"ONNX export/quantization failed: {e}")

            # Commit volume after successful training (ADR-024: explicit commits)
            volume_outputs.commit()
            logger.info("Checkpoint committed to volume")

            # Cleanup old checkpoints (keep last 5)
            try:
                from volume_utils import cleanup_old_checkpoints

                cleanup_old_checkpoints(
                    volume_outputs, "/outputs/checkpoints/classifier", keep_last_n=5
                )
            except Exception as e:
                logger.warning(f"Cleanup failed: {e}")

            logger.info("Training completed successfully")
            return {"status": "completed", "output": output, "val_acc": val_acc}

        except subprocess.CalledProcessError as e:
            logger.error(f"Dataset download failed: {e}")
            logger.error(f"stdout: {e.stdout}, stderr: {e.stderr}")
            volume_outputs.commit()
            raise TrainingError(f"Dataset download failed: {e}") from e

        except RuntimeError as e:
            logger.error(f"Runtime error during training: {e}")
            log_gpu_memory(logger, "Before cleanup | ")
            cleanup_memory()
            volume_outputs.commit()
            raise TrainingError(f"Training failed: {e}") from e

        except Exception as e:
            logger.error(f"Unexpected error: {e}", exc_info=True)
            volume_outputs.commit()
            raise TrainingError(f"Training failed with unexpected error: {e}") from e

        finally:
            cleanup_memory()
            logger.info("Final memory cleanup completed")


@app.local_entrypoint()
def main(
    data_dir: str = "/data/cats",
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-4,
    backbone: str = "resnet18",
    output: str | None = None,
    num_workers: int = 0,
    pretrained: bool = True,
    mixed_precision: bool = True,
    gradient_clip: float = 1.0,
    warmup_epochs: int = 2,
    split_manifest: str | None = None,
):
    """Local entrypoint for Modal CLI."""
    trainer = ClassifierTrainer()
    result = trainer.train.remote(
        data_dir=data_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        backbone=backbone,
        output=output,
        num_workers=num_workers,
        pretrained=pretrained,
        mixed_precision=mixed_precision,
        gradient_clip=gradient_clip,
        warmup_epochs=warmup_epochs,
        split_manifest=split_manifest,
    )
    print(f"Training completed: {result}")


# =============================================================================
# Local Training Functions (unchanged from original)
# =============================================================================


def train(
    data_dir: str,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-4,
    backbone: str = "resnet18",
    output: str = "cats_model.pt",
    num_workers: int = 2,
    pretrained: bool = True,
    mixed_precision: bool = False,
    gradient_clip: float = 1.0,
    warmup_epochs: int = 2,
    log_file: str | None = None,
    logger: logging.Logger | None = None,
    seed: int = 42,
    resume: bool = True,
    split_manifest: str | None = None,
) -> float:
    """Full training loop with validation, checkpointing, and memory management.

    Args:
        resume: If True, automatically resume from an existing checkpoint at
                ``output`` (enables Modal retry/preemption recovery).
    """
    if logger is None:
        logger = setup_logging(log_file)

    logger.info("=" * 60)
    logger.info("Starting cats classifier training")
    logger.info(f"Configuration: {locals()}")

    set_seed(seed)
    logger.info(f"Random seed set to {seed}")

    data_path = Path(data_dir)
    if not data_path.exists():
        raise DataLoadError(f"Dataset directory not found: {data_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        log_gpu_memory(logger, "Initial | ")

    from dataset import cats_dataloader
    from dataset_manifest import dataset_fingerprint
    from model import cats_model, count_parameters
    from model_contract import classifier_metadata
    from splits import read_split_manifest, split_manifest_summary

    try:
        train_loader, val_loader = cats_dataloader(
            root=data_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
            split_manifest=split_manifest,
        )
        logger.info(
            f"Data loaders created: {len(train_loader)} train batches, "
            f"{len(val_loader)} val batches"
        )
    except Exception as e:
        raise DataLoadError(f"Failed to create data loaders: {e}") from e

    training_dataset = train_loader.dataset
    num_classes = len(
        training_dataset.classes
        if hasattr(training_dataset, "classes")
        else training_dataset.dataset.classes
    )
    split_info = None
    if split_manifest is not None:
        split_info = split_manifest_summary(read_split_manifest(split_manifest))
    dataset_hash = dataset_fingerprint(data_dir)
    dataset_provenance = {
        "dataset_hash": dataset_hash,
        "split": split_info,
    }
    metadata = classifier_metadata(
        backbone=backbone,
        num_classes=num_classes,
        dataset_version=dataset_hash,
        split_manifest_hash=split_info["split_hash"] if split_info else None,
    )
    model = cats_model(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained,
    ).to(device)

    logger.info(
        f"Model: {backbone} | Classes: {num_classes} | "
        f"Parameters: {count_parameters(model):,}"
    )

    tracker = ExperimentTracker("tiny-cats-classifier")
    params = {
        "backbone": backbone,
        "num_classes": num_classes,
        "batch_size": batch_size,
        "learning_rate": lr,
        "pretrained": pretrained,
        "mixed_precision": mixed_precision,
        "gradient_clip": gradient_clip,
        "warmup_epochs": warmup_epochs,
        "epochs": epochs,
        "seed": seed,
    }
    tracker.start_run(
        params, run_name=f"{backbone}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    # Class-balanced cross entropy: weight each class by inverse frequency so
    # the minority class (other/dogs) is not starved by the cat-heavy data.
    training_samples = (
        training_dataset.samples
        if hasattr(training_dataset, "samples")
        else [
            training_dataset.dataset.samples[index]
            for index in training_dataset.indices
        ]
    )
    support = [0] * num_classes
    for _, label in training_samples:
        support[label] += 1
    class_weights = torch.tensor(
        [len(training_samples) / (num_classes * max(c, 1)) for c in support],
        dtype=torch.float32,
    ).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    logger.info(f"Class-balanced loss weights: {class_weights.tolist()}")

    # LR scheduler with warmup and cosine annealing using LambdaLR (ADR-032)
    def lr_lambda(current_epoch):
        if current_epoch < warmup_epochs:
            # Linear warmup: 0.01 -> 1.0
            return 0.01 + 0.99 * float(current_epoch) / float(max(1, warmup_epochs))
        # Cosine annealing: 1.0 -> 0.0
        progress = float(current_epoch - warmup_epochs) / float(
            max(1, epochs - warmup_epochs)
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda)

    scaler = (
        torch.amp.GradScaler("cuda")
        if mixed_precision and torch.cuda.is_available()
        else None
    )
    if scaler:
        logger.info("Mixed precision training enabled (AMP)")

    if batch_size < 32:
        logger.warning(f"Small batch size ({batch_size}) may affect training stability")

    best_val_acc: float | None = None
    start_epoch = 1
    shutdown_requested = False

    # Auto-resume: if a checkpoint exists at the output path, load it so that
    # Modal retries and preemptions don't restart from epoch 0.
    output_path = Path(output)
    if resume and output_path.exists():
        try:
            model, optimizer, start_epoch = load_checkpoint(
                output_path, model, optimizer, logger
            )
            best_val_acc = resume_best_val_acc(output_path)
            logger.info(
                f"Resumed from epoch {start_epoch - 1}, "
                f"best_val_acc={best_val_acc if best_val_acc is not None else 0.0:.4f}"
            )
        except Exception as exc:
            logger.warning(
                f"Could not resume from {output_path}: {exc}. Starting fresh."
            )
            start_epoch = 1
            best_val_acc = None

    def signal_handler(signum: int, frame: Any) -> None:
        nonlocal shutdown_requested
        logger.warning(f"Received signal {signum}, will finish current epoch and stop")
        shutdown_requested = True

    old_handler = signal.signal(signal.SIGINT, signal_handler)
    old_handler_term = signal.signal(signal.SIGTERM, signal_handler)

    try:
        for epoch in range(start_epoch, epochs + 1):
            epoch_start = time.time()

            try:
                train_loss, train_acc = train_one_epoch(
                    model=model,
                    loader=train_loader,
                    optimizer=optimizer,
                    loss_fn=loss_fn,
                    device=device,
                    epoch=epoch,
                    logger=logger,
                    scaler=scaler,
                    gradient_clip=gradient_clip,
                )

                val_loss, val_acc = validate(
                    model=model,
                    loader=val_loader,
                    loss_fn=loss_fn,
                    device=device,
                    logger=logger,
                )

                scheduler.step()
                current_lr = scheduler.get_last_lr()[0]

                elapsed = time.time() - epoch_start

                logger.info(
                    f"Epoch {epoch:>3}/{epochs} | "
                    f"Train loss: {train_loss:.6e} acc: {train_acc:.3f} | "
                    f"Val loss: {val_loss:.6e} acc: {val_acc:.3f} | "
                    f"LR: {current_lr:.2e} | "
                    f"Time: {elapsed:.1f}s"
                )

                tracker.log_metrics(
                    {
                        "train_loss": train_loss,
                        "train_accuracy": train_acc,
                        "val_loss": val_loss,
                        "val_accuracy": val_acc,
                        "learning_rate": current_lr,
                        "epoch": epoch,
                    },
                    step=epoch,
                )

                is_best = best_val_acc is None or val_acc > best_val_acc
                if is_best:
                    best_val_acc = val_acc

                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    val_acc=val_acc,
                    path=output,
                    logger=logger,
                    is_best=is_best,
                    metadata=metadata,
                    dataset=dataset_provenance,
                )

                cleanup_memory()

                if shutdown_requested:
                    logger.info("Shutdown requested, saving checkpoint and stopping...")
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        val_acc=val_acc,
                        path=output,
                        logger=logger,
                        metadata=metadata,
                        dataset=dataset_provenance,
                    )
                    break

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.error(f"OOM at epoch {epoch}, trying to recover...")
                    cleanup_memory()
                    continue
                raise

            except Exception as e:
                logger.error(f"Error in epoch {epoch}: {e}", exc_info=True)
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    val_acc=best_val_acc if best_val_acc is not None else 0.0,
                    path=output.replace(".pt", "_error.pt"),
                    logger=logger,
                    metadata=metadata,
                    dataset=dataset_provenance,
                )
                raise TrainingError(f"Training failed at epoch {epoch}: {e}") from e

        reported_best = best_val_acc if best_val_acc is not None else 0.0
        logger.info("=" * 60)
        logger.info(f"Training complete. Best val accuracy: {reported_best:.4f}")
        logger.info(f"Latest checkpoint: {output}")
        logger.info(f"Best checkpoint: {best_checkpoint_path(output)}")
        log_gpu_memory(logger, "Final | ")

        tracker.log_metrics({"best_val_accuracy": reported_best})
        tracker.log_artifact(output)
        tracker.end_run()

        return reported_best

    finally:
        signal.signal(signal.SIGINT, old_handler)
        signal.signal(signal.SIGTERM, old_handler_term)


def cli() -> None:
    """Run local classifier training from the installed console script."""
    args = parse_args()
    try:
        train(
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            backbone=args.backbone,
            output=args.output,
            num_workers=args.num_workers,
            pretrained=not args.no_pretrained,
            mixed_precision=args.mixed_precision,
            gradient_clip=args.gradient_clip,
            warmup_epochs=args.warmup_epochs,
            log_file=args.log_file,
            split_manifest=args.split_manifest,
        )
    except (TrainingError, DataLoadError) as error:
        logging.error("Training failed: %s", error)
        sys.exit(1)
    except KeyboardInterrupt:
        logging.info("Training interrupted by user")
        sys.exit(130)


if __name__ == "__main__":
    cli()
