"""src/checkpoint_io.py

Atomic checkpoint publication shared by the classifier and DiT training paths.

A checkpoint that automatic resume or ONNX export will read must never be
written in place: a failed or interrupted ``torch.save`` destroys the previous
usable file and leaves a truncated one behind (issue #268).  ``torch.save`` also
cannot be retried safely by a later writer when a crash leaves its staging file
at a fixed name.

:func:`publish_checkpoint` serializes into a *unique sibling* staging file,
flushes it durably, closes it, and only then renames it onto the target, so
readers observe either the previous checkpoint or the complete new one.
Staging must be a sibling: ``os.replace`` is atomic within a filesystem and
cannot be guaranteed to be across them.

Remote volume commits are not part of this contract.  The Modal wrappers keep
their explicit ``volume.commit()`` calls (ADR-024); this module only replaces a
local file.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import IO, Any

import torch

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

    The payload is serialized into a unique sibling staging file, flushed and
    closed, and only then renamed onto ``path`` with :func:`os.replace`.  Readers
    see either the previous checkpoint or the complete new one, never a partial
    write.

    On any failure the staging file this call created is removed and the
    original error is propagated, so whatever was previously at ``path`` stays
    byte-identical and loadable.  A staging file this call did not create (for
    example another writer's in-flight copy) is never touched.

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
