# AGENTS.md

AI agent guidance for tiny-cats-model (cat image classification with DiT).

## Quick Commands

```bash
# Install & setup
pip install -r requirements.txt && bash data/download.sh

# Training (Modal GPU) - Optimized (100k steps with early stopping)
bash scripts/train_dit_high_accuracy.sh

# Local testing
python src/train_dit.py --data-dir data/cats --steps 100 --batch-size 8

# Quality gate (ONNX extras live in the project venv, not system Python)
PATH="$PWD/.venv/bin:$PATH" bash scripts/quality-gate.sh

# Harness sensors (do-harness): computational guardrails, not self-assessment
npx -y do-harness verify --set verification --changed
python scripts/check_modal_container_contract.py
python scripts/check_action_pins.py
```

> **Gate interpreter:** run the gate with `.venv/bin` on `PATH`. The system
> Python is externally managed (PEP 668) and lacks `onnx`/`onnxruntime`/
> `onnxscript`, so the frontend-metadata check and the end-to-end pipeline
> otherwise fail with a misleading "STALE: onnx is required" error.

> **do-harness versions:** git hooks prefer `command -v do-harness` over the npx
> package. Keep the PATH binary at the same version as the workspace schema
> (`do-harness doctor` / `do-harness init-db --check`); a stale binary fails
> every commit with `state database has migration N, newer than this binary`.
> Set `DO_HARNESS_BIN` to override.

## Training

### Modal GPU Training

```bash
# Classifier (resnet18)
modal run src/train.py --data-dir /data/cats --epochs 20 --batch-size 64

# DiT Generator (optimized - 100k with early stopping)
modal run src/train_dit.py --data-dir /data/cats --steps 100000 --batch-size 512

# Custom configuration
modal run src/train_dit.py --data-dir /data/cats --steps 50000 --batch-size 512 --lr 5e-5 --warmup-steps 2000

# YAML config (applied as defaults; explicit flags still win)
python src/train_dit.py --data-dir data/cats --config configs/dit_train_config.yaml
```

### Training Options

| Option | Default | Description |
|--------|---------|-------------|
| `--steps` | 100,000 | Global target steps — a resume performs `max(0, steps − completed)` (issue #163) |
| `--batch-size` | 512 | Batch size (increased for better gradients) |
| `--lr` | 5e-5 | Learning rate |
| `--warmup-steps` | 2,000 | LR warmup (shorter = faster convergence) |
| `--min-lr` | 1e-6 | LR floor for the cosine decay |
| `--schedule-steps` | = `--steps` | Campaign-wide LR-cosine horizon; per-slice targets never shorten it (persisted in the checkpoint) |
| `--val-split` | 0.05 | Held-out fraction used for checkpoint selection (0 disables) |
| `--timestep-sampling` | uniform | `uniform` or `logit_normal` (mid-trajectory focus) |
| `--augmentation-level` | full | basic/medium/full |
| `--experiment-id` | dit-breed-conditioned-v4 | Manifest identity; resumes must match |
| `--allow-experiment-mismatch` | false | Override manifest rejection (explicit migration) |

> **Resume semantics (issue #163):** `--steps` is a *global* target — resuming
> a checkpoint at 60k with `--steps 400000` performs exactly 340,000 more
> steps; an already-complete target is a successful no-op that never
> overwrites the checkpoint. Every checkpoint embeds an immutable experiment
> manifest (architecture, dataset hash, breed mapping, optimizer-critical
> settings, seed), mirrored to `training_state.json` beside it; a resume whose
> manifest differs fails clearly unless `--allow-experiment-mismatch` is
> passed. Corrupt checkpoints quarantine to `*.corrupt` (ADR-058);
> architecture-incompatible ones are rejected, never silently restarted.
> Early stopping records `converged: true` alongside the step it *actually*
> reached, so `completed_steps` is never inflated to the target; a converged
> run still counts as finished for its target (publication proceeds), while a
> resume from it continues toward a higher target.

> **Modal paths:** use absolute container paths (`/data/cats`, `/outputs/...`) — relative
> `data/cats` only exists on the local machine, and Modal 1.0+ requires `--data-dir`
> (positional args fail with `Got unexpected extra argument`). See ADR-048/ADR-051/ADR-054.
> Selection and early stopping use the held-out validation loss (EMA weights when available),
> not the augmented training-batch average.

### Modal Container Import Contract (ADR-068)

`modal run` mounts the entrypoint at `/root/train_dit.py` and imports it during
container hydration — before `@modal.enter`, before `chdir`. The image copies
live in `/app`, so `src/train_dit.py` bootstraps `sys.path` **above** its first
local import and the image sets `PYTHONPATH=/app`.

```bash
# Guardrail: mounts + PYTHONPATH + bootstrap order + foreign-cwd import
python scripts/check_modal_container_contract.py
```

Rules: a module imported by `train_dit.py` must be mounted with
`add_local_file` into the `PYTHONPATH` directory; local imports stay below the
bootstrap; never fix a startup `ModuleNotFoundError` by deleting the import or
wrapping it in `try/except`. See `@skill modal-container-contract`.

### Early Stopping

Training automatically stops when loss plateaus for 3 consecutive evaluations (every 10k steps). This typically occurs at 50k-80k steps, saving 60-80% cost.

A stopped run is written as `converged: true` plus the step it actually
reached — `completed_steps` is never stamped with the target, so
`providers.py verify` and the artifact gates see real progress. Resuming a
converged checkpoint starts a **fresh** patience window (the counter is not
inherited — inheriting a saturated one made every pool slice after the first
stop after ~500 steps).

## GitHub Actions

Production training runs as **bounded, resumable slices** (ADR-065/066).
GitHub Actions is the control plane — it plans slices, launches real GPU sessions
and verifies artifacts; it never trains on CPU. `--steps` is always the *global*
target, and GitHub-hosted runners cap a job at 6h, so one job is one slice.

```bash
# Free-only bounded slices (Kaggle → eligibility-approved Lightning)
gh workflow run train-pool.yml -f steps=615000 -f slice_size=15000 -f provider=auto

# Target already reached: plan succeeds, no provider session launches
gh workflow run train-pool.yml -f steps=600000 -f slice_size=15000 -f provider=auto

# Lightning requires explicit free-only account verification
gh workflow run train-pool.yml -f provider=lightning

# Control plane without launching anything
python src/providers.py gate --provider auto
python src/providers.py plan --steps 615000 --slice-size 15000
python src/providers.py verify --state-file checkpoints/pool/training_state.json \
  --checkpoint checkpoints/pool/dit_model.pt --target 60000

# Monitor runs and list secret names only
gh run list
gh run view <run-id>
gh run watch
gh secret list
```

> **Provider fallback (ADR-067):** scheduled `train-pool.yml` runs use the
> free-only order Kaggle → Lightning. Lightning runs only after
> `LIGHTNING_FREE_ONLY_VERIFIED=true` has been set following explicit account
> billing verification; Modal is never part of this automatic chain.
> Kaggle requires the `KAGGLE_API_TOKEN` secret and optional
> `KAGGLE_KERNEL_ID` / `KAGGLE_HF_TOKEN_DATASET` repository variables. Fallback
> happens only on a definite prelaunch refusal; a slice that started and then
> failed never switches providers.

> **Note:** `Speed: X steps/s` reports the current logging interval, not wall-clock
> throughput. T4 measurements from 2026-09-12 were 1.16 steps/s at batch 32,
> 0.45 at batch 64, and 0.17 at batch 128 (128x128, AMP); the planning baseline
> `gpu_pool.T4_STEPS_PER_SECOND = 0.06` (batch-512-equivalent) reflects them and
> is confirmed by `python scripts/benchmark_estimates.py --tune`. Current
> free-only `train-pool.yml` output is attached as `provider-training-log-*`;
> inspect those logs rather than relying on workflow status alone. Modal-specific
> overhead guidance in ADR-057 applies only to the separate Modal path.

## Authentication

### Modal (1.0+)
```bash
modal token new          # Configure (NOT 'token set')
modal token info         # Verify
```

### HuggingFace
```bash
# Local
export HF_TOKEN=hf_xxx

# GitHub Secrets
gh secret set HF_TOKEN --body "hf_xxx"
```

Generate token: https://huggingface.co/settings/tokens (write permission)

### Kaggle (provider fallback)
```bash
export KAGGLE_API_TOKEN=xxx   # kaggle.com → Settings → API → Generate New Token

# GitHub Secrets / variables used by the pool (ADR-067)
gh secret set KAGGLE_API_TOKEN --body "xxx"
gh variable set KAGGLE_KERNEL_ID -b "d-oit/tiny-cats-dit-slice"
gh variable set KAGGLE_HF_TOKEN_DATASET -b "d-oit/tiny-cats-hf-token"
```

Kaggle cannot attach secrets at kernel-push time (kaggle-api#582), so the
kernel reads `HF_TOKEN` from the private dataset
(`/kaggle/input/<dataset>/HF_TOKEN`), the environment, or Kaggle Secrets.

Cross-provider resume needs *dataset-identity parity*: a Kaggle slice must
materialise the data with `data/download.py` (`--force-download`, on by
default) and discard any leftover `/kaggle/working` copy. A stale copy from a
mounted dataset silently changes the `sha256-content-v2` identity, so every
later resume on another provider is rejected (step-540000, 2026-11-02).
Kaggle exposes 2 T4s while Modal exposes 1, so RNG restore clamps saved CUDA
states to the local device count instead of raising `IndexError`.

## Code Style

- Ruff linting + formatting (88 char line)
- Type hints required
- 500 LOC max per file

## Testing

```bash
# All tests (unit + GPU pool + train chain simulation)
pytest tests/ -v

# GPU pool abstraction tests
pytest tests/test_gpu_pool.py -v

# Browser model manifest + release history: bundled artifacts, digests and
# immutable Hub revision (issue #204)
python scripts/generate_frontend_metadata.py --check
pytest tests/test_model_release.py -v

# Eval metric math (confusion matrix, P/R/F1, aggregate F1) + report regression
# evaluation_report.json is the golden source; a retrain regenerating it
# auto-refreshes the report-driven regression test (no constant edits).
pytest tests/test_eval.py -v

# Slow real-data eval (self-skips if data/cats or checkpoint absent)
pytest tests/test_eval.py -m slow

# Train chain & fallback integration tests
pytest tests/test_train_chain.py -v

# Fallback chain simulation (standalone)
python scripts/test_fallback_chain.py

# End-to-end training pipeline: CPU smoke + exact resume (10 -> 20) + ONNX
# export/runtime inference + quantized ONNX + artifact package/refusal gates
python scripts/verify_training_pipeline.py

# GPU hour estimation calibration
python scripts/benchmark_estimates.py
python scripts/benchmark_estimates.py --tune

# E2E (Playwright)
npx playwright test
# Without a working WASM runtime (some sandboxes kill the ONNX session), the
# benchmark spec self-skips after a short probe. The classifier spec needs the
# runtime too, so the always-runnable suite is the remote generation client:
npx playwright test tests/e2e/generation.spec.ts --project=chromium

# Full verification
bash scripts/quality-gate.sh
```

## Security

- Never commit tokens/secrets
- Use environment variables or GitHub Secrets
- Token rotation: Every 90 days

## PR Rules

- Run quality gate before commit
- Never merge if CI fails
- Use specialist agents for CI fixes

## Extended Documentation

- [Training](agents-docs/training.md)
- [CI/CD](agents-docs/ci-cd.md)
- [Security](agents-docs/security.md)
- [Skills](agents-docs/skills.md)
- [Auth Troubleshooting](agents-docs/auth-troubleshooting.md)
- [Learnings](agents-docs/learnings.md)

# Token Optimization Rules

Never run raw testing, linting, or building commands directly in the terminal.

- For build/test: `bash .agents/skills/token_safe_exec.sh "<command>"`
- For lint/format: `python .agents/skills/smart_lint.py "<command>"`
