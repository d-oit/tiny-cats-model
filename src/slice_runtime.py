"""Shared canonical-Hub slice runtime for control-plane training providers.

These two helpers implement the campaign slice contract (ADR-063/ADR-064/ADR-067)
that every provider adapter must share:

* ``pull_resume_checkpoint`` resolves the experiment-aware ``latest`` pointer
  instead of the legacy flat ``pool/dit_model_ema.pt`` file, so a slice never
  resumes from stale flat state.
* ``push_progress_backstop`` is the canonical safety push for a run that ended
  between the trainer's interval-boundary pushes.
* ``verify_hub_progress`` asserts after a session that its progress actually
  reached the Hub pointer, so silent push failures fail the slice loudly.

They were moved here from ``scripts/train_kaggle.py`` so Lightning (and any
future provider) shares the exact working implementations rather than a copy.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger("slice_runtime")


def push_progress_backstop(
    *,
    checkpoint_dir: Path,
    hub_repo: str,
    experiment_id: str,
    hub_push_interval: int,
    token: str | None = None,
) -> str:
    """Canonical Hub safety push for a run that ended between intervals.

    ``train_dit_local`` pushes the canonical layout (immutable ``step-XXXXXX``
    snapshots + the ``latest/manifest.json`` pointer, ADR-064) every
    ``--hub-push-interval`` steps. A crash or early stop *between* boundaries
    would otherwise leave the newest checkpoint local-only; pushing on a
    boundary again would only re-upload an identical snapshot, so this skips
    that case.

    Returns the outcome so a caller can fail a session whose checkpoint never
    reached the Hub: ``pushed``/``boundary`` (the Hub holds this step),
    ``skipped`` (nothing to push), ``failed`` (a push attempt raised),
    ``disabled`` (push cadence off), ``unavailable`` (transport missing).
    """
    if hub_push_interval <= 0:
        return "disabled"
    try:
        from gpu_pool import push_checkpoint_to_hub
        from training_state import TRAINING_STATE_FILENAME, read_training_state
    except Exception as exc:  # pragma: no cover - import environment issue
        logger.warning(f"Canonical backstop push unavailable: {exc}")
        return "unavailable"

    state_path = checkpoint_dir / TRAINING_STATE_FILENAME
    state = read_training_state(state_path)
    completed = state.get("completed_steps") if state else None
    if not isinstance(completed, int) or completed <= 0:
        logger.warning("No completed_steps in the training state; backstop skipped")
        return "skipped"
    if completed % hub_push_interval == 0:
        logger.info(
            f"Step {completed:,} sits on a Hub push boundary; no backstop needed"
        )
        return "boundary"

    pushed = 0
    failed = 0
    for name in ("dit_model.pt", "dit_model_ema.pt"):
        path = checkpoint_dir / name
        if not path.is_file():
            continue
        try:
            pushed_ok = push_checkpoint_to_hub(
                checkpoint_path=path,
                hub_repo=hub_repo,
                checkpoint_name=name,
                token=token,
                experiment_id=experiment_id,
                completed_steps=completed,
                training_state_path=state_path,
            )
            if pushed_ok:
                pushed += 1
            else:
                failed += 1
                logger.warning(f"Backstop push failed for {name}")
        except Exception as exc:
            failed += 1
            logger.warning(f"Backstop push failed for {name}: {exc}")
    if pushed:
        logger.info(f"Backstop push complete at step {completed:,}")
    if failed:
        return "failed"
    return "pushed" if pushed else "skipped"


def verify_hub_progress(
    *,
    checkpoint_dir: Path,
    hub_repo: str,
    experiment_id: str,
    target_steps: int,
    previous_steps: int | None = None,
    token: str | None = None,
) -> str:
    """Assert the session's progress reached the canonical Hub pointer.

    Reads the local ``training_state.json`` beside the checkpoint and compares
    it with the Hub ``latest/manifest.json`` pointer. The trainer treats Hub
    pushes as best-effort (a failed mid-run push is only a warning), so a slice
    whose checkpoint never reached the Hub still exits 0 — the control plane
    then sees a zero-progress session with no failure message (issue #231:
    a week of ``COMPLETE`` Kaggle kernels while the pointer stayed at 660,000
    of 675,000). This gate turns that silent stall into a loud error.

    Returns ``verified`` when the Hub is at/after the local step, and raises
    ``RuntimeError`` when:

    * the Hub pointer is behind the local checkpoint — the end-of-run push
      failed, so the slice's work is local-only and every later slice would
      replay it; or
    * ``previous_steps`` (the pointer before the session) is unchanged and the
      local step is still short of the target — the session trained nothing
      toward an unreached target (a successful no-op is only legitimate at or
      past the target, or when early stopping converged the run).

    An unreadable/absent pointer or missing local state is a warning, not an
    error: first pushes and offline verification must stay possible.
    """
    try:
        from gpu_pool import fetch_pool_pointer
        from training_state import TRAINING_STATE_FILENAME, read_training_state
    except Exception as exc:  # pragma: no cover - import environment issue
        logger.warning(f"Hub progress verification unavailable: {exc}")
        return "unavailable"

    state = read_training_state(checkpoint_dir / TRAINING_STATE_FILENAME)
    completed = state.get("completed_steps") if state else None
    if not isinstance(completed, int) or completed <= 0:
        logger.warning("No completed_steps in the training state; cannot verify")
        return "skipped"

    try:
        pointer = fetch_pool_pointer(hub_repo, experiment_id, token=token)
    except Exception as exc:
        logger.warning(f"Could not read the Hub pointer; not verifying: {exc}")
        return "unavailable"
    if pointer is None:
        logger.warning("No pool pointer on the Hub; not verifying")
        return "skipped"
    remote_value = pointer.get("completed_steps")
    if remote_value is None:
        logger.warning("Hub pointer has no readable completed_steps; not verifying")
        return "unavailable"
    try:
        remote = int(remote_value)
    except (TypeError, ValueError):
        logger.warning("Hub pointer has an unreadable completed_steps; not verifying")
        return "unavailable"

    if remote < completed:
        raise RuntimeError(
            f"Hub pointer is behind the session: local completed {completed:,} "
            f"but the Hub pointer reads {remote:,}. The end-of-run Hub push "
            "failed, so this slice's checkpoint never reached the Hub and the "
            "campaign cannot advance (check the HF token's write access and "
            "the repo's storage quota)."
        )
    if (
        previous_steps is not None
        and completed <= previous_steps
        and completed < target_steps
        and (state or {}).get("converged") is not True
    ):
        raise RuntimeError(
            f"Session made no progress toward the target: the Hub pointer sat "
            f"at {previous_steps:,} before the run and both it and the local "
            f"checkpoint still read {completed:,} < target {target_steps:,}. "
            "The resume trained nothing — check the pulled checkpoint's step "
            "count against --steps and the kernel log."
        )
    logger.info(
        f"Hub progress verified: pointer at {remote:,}, session at {completed:,}, "
        f"target {target_steps:,}"
    )
    return "verified"


def pull_resume_checkpoint(
    *,
    hub_repo: str,
    checkpoint_dir: Path,
    experiment_id: str,
    token: str | None = None,
) -> Path | None:
    """Pull the newest committed snapshot for a campaign slice.

    Resolves the canonical ``latest`` pointer (issue #163 WP3) instead of the
    legacy flat ``pool/dit_model_ema.pt`` file. That flat file is a pre-WP3
    leftover: resuming a 2026-10-31 Kaggle slice from it replayed steps
    60k->87.5k while the Hub already held 531,238, so the stale-push guard
    discarded the whole session.
    """
    from gpu_pool import pull_checkpoint_from_hub

    pulled = pull_checkpoint_from_hub(
        hub_repo=hub_repo,
        checkpoint_name="dit_model_ema.pt",
        output_dir=str(checkpoint_dir),
        token=token,
        experiment_id=experiment_id,
    )
    return Path(pulled) if pulled else None
