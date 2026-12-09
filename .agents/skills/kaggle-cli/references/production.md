# Production Kaggle kernels: tiny-cats-model

This is a repository-specific overlay for operating the free-only GPU pool. The
workflow and provider code remain authoritative: `.github/workflows/train-pool.yml`,
`.github/workflows/gpu-pool-check.yml`, `src/kaggle_provider.py`, and
`agents-docs/training.md`.

## Launch boundary

- Launch production slices through `train-pool.yml` on `main`; do not bypass the
  provider gate with `kaggle kernels push`.
- Prefer `provider=auto`: Kaggle first, then Lightning only after the explicit
  free-only eligibility gate. This workflow rejects Modal and `all`.
- `steps` is the global campaign target, not additional steps. `slice_size`
  bounds each provider session; the production default is 15,000. Derive the
  next global target from the current canonical Hub pointer, never a stale
  checkpoint filename.
- The current campaign uses batch size 32, LR `5e-5`, `MIN_LR=1e-5`, Hub resume
  and publication, and a 5,000-step Hub push interval. Confirm workflow inputs
  and repository variables before changing these values.
- Do not launch while another pool workflow is active or the current Kaggle
  status is `NEW_SCRIPT`, `QUEUED`, or `RUNNING`.

## Preflight and launch

Check active pool runs and inspect provider state before dispatch:

```bash
gh run list --repo d-oit/tiny-cats-model --workflow train-pool.yml --limit 10
gh workflow run gpu-pool-check.yml --ref main -f action=inspect
```

`inspect` is CPU-only. It checks Lightning teamspaces before Kaggle, but the
Kaggle status step runs with `if: always()`. If the overall workflow fails at
Lightning, inspect the separate Kaggle step output rather than treating the
workflow conclusion as the Kaggle result.

Dispatch one bounded continuation, substituting the actual next global target:

```bash
gh workflow run train-pool.yml --ref main \
  -f provider=auto -f steps=<global-target> -f slice_size=15000 \
  -f batch_size=32 -f lr=5e-5 -f hub_resume=true \
  -f push_to_hub=true -f hub_push_interval=5000 \
  -f allow_experiment_mismatch=false
```

The workflow records and validates the canonical pointer before launch. A real
successful slice must pass the after-launch pointer advancement assertion; a
successful GitHub job without checkpoint evidence is not production progress.

## Monitor and collect evidence

```bash
gh run view <run-id> --log
gh run download <run-id> --name provider-training-log-<target> --dir <evidence-dir>
gh run download <run-id> --name provider-report-<target> --dir <evidence-dir>
kaggle kernels status <owner>/<kernel-slug>
kaggle kernels logs <owner>/<kernel-slug>
```

The Kaggle CLI `status` and `logs` commands refer to the latest kernel run, not
an arbitrary historical version. Record the pushed version from the
`KAGGLE_SLICE_JSON` line in the GitHub log. The provider-log artifact contains
`provider-launch.log`; `kaggle-training.log` is present only when Kaggle
produced and the adapter retrieved a `.log` output. No `.log` means no log file
was retrieved; it does not establish that training ran or stopped.

Review all three files in `provider-report-<target>`:

- `provider_report_<target>.json`: actual provider, outcome, and actual
  `completed_steps`.
- `slice_verification_<target>.json`: checkpoint/state validity and actual
  step relative to the target.
- `pool_pointer_<target>.json`: pre-slice step, `pointer_after`, and pointer
  assertion outcome.

Report progress only from a valid checkpoint and canonical pointer advancement.
If a slice is partial, use the actual Hub pointer for any later plan; never
inflate the step count to the requested target. Use the same pinned evaluation
protocol and immutable checkpoint digest for before/after quality comparisons.

## Queue, timeout, and recovery

`NEW_SCRIPT`, `QUEUED`, and `RUNNING` are nonterminal. An accepted push followed
by an Actions polling timeout is ambiguous: the GitHub adapter stops polling,
but Kaggle may still start or continue the kernel. Recheck status and the Hub
pointer; do not resubmit, start a second provider, or claim progress until the
existing run is terminal and its checkpoint evidence is verified. Automatic
fallback is for definite prelaunch refusals only.

The public Kaggle CLI documents status, logs, and whole-kernel deletion; it has
no cancel-by-version command. The public session-cancel API requires a session
ID that the status response does not expose ([Kaggle CLI issue #1169](https://github.com/Kaggle/kaggle-cli/issues/1169)).
Do not use undocumented editor endpoints. `kaggle kernels delete <kernel>`
removes the kernel resource, not one queued version; never use it as an
automatic cancellation workaround. If the run remains queued, stop automation
and escalate through Kaggle support or an explicitly authorized operator
action.

Use GitHub Actions secrets for `KAGGLE_API_TOKEN` and `HF_TOKEN`. Never print,
copy into logs, or expose token values. Do not use token-printing CLI commands.
