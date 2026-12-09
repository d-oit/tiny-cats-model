---
name: kaggle-cli
description: >
  Use the Kaggle CLI for production kernel operations, especially bounded
  free-only GPU-pool training: monitor launches, diagnose queued or timed-out
  runs, inspect logs, verify checkpoint progress, and recover safely. In
  tiny-cats-model, follow the production workflow instead of bypassing it with
  direct kernel pushes. Use other references for explicitly requested
  nonproduction Kaggle CLI tasks.
---

# Kaggle CLI — Production Operations

Use this skill to answer or operate on the `kaggle` command-line tool. Treat
this skill and its references as the available command guide.

## Production-first usage

For this repository, production training is launched and gated by GitHub
Actions, not an ad hoc `kaggle kernels push`. Read
[`references/production.md`](references/production.md) before a production
launch, timeout recovery, or queued-run diagnosis. Use Kaggle CLI `status` and
`logs` for observation; do not use write or delete commands unless explicitly
requested.

## Quick Start

```bash
pip install kaggle
kaggle --help
```

Authentication options:

```bash
kaggle auth login
# or set KAGGLE_API_TOKEN
# or place an access token in ~/.kaggle/access_token
# or use legacy ~/.kaggle/kaggle.json credentials
```

## Command Tree

```text
kaggle
├── competitions | c
│   ├── list, files, download, submit, submissions, leaderboard
│   ├── team-submissions, episodes, replay, logs, pages
│   └── topics {list, show}, topic-messages
├── datasets | d
│   ├── list, files, download, init, create, version
│   ├── metadata, status, delete
│   └── topics {list, show}
├── kernels | k
│   └── list, files, init, push|update, pull|get, output, status, logs, delete
├── models | m
│   ├── list, init, create, get, update, delete
│   ├── topics {list, show}
│   └── variations | instances | v | i
│       ├── get, init, create, files, list, update, delete
│       └── versions | v {list, create, download, files, delete}
├── files {upload}
├── forums | f {list, topics {list, show}}
├── benchmarks | b
│   ├── auth, init
│   ├── tasks | t {push, run, list, status, download, log|logs, models, delete, publish}
│   └── topics {list, show}
├── config {view, set, unset}
├── auth {login, print-access-token, revoke}
├── quota
└── search
```

Note: the CLI accepts aliases such as `kernels get` for `kernels pull` and
`kernels update` for `kernels push`. Do not recommend
`models variations versions init`; use `models variations init` for variation
metadata instead.

## Reference Map

Read only the reference needed for the user's task:

- [Production GPU-pool runbook](references/production.md) - bounded free-only launch, monitoring, progress evidence, and safe recovery.
- [Competitions](references/competitions.md) - competition discovery, files, downloads, submissions, leaderboards, simulations, pages, topics.
- [Datasets](references/datasets.md) - dataset search, files, downloads, metadata, create/version/status/delete, topics.
- [Kernels](references/kernels.md) - notebook/script discovery, metadata, push/pull, outputs, status, logs, delete.
- [Models](references/models.md) - model records, metadata, create/get/update/delete, model topics.
- [Model Variations](references/model_variations.md) - create and manage framework-specific model variations.
- [Model Variation Versions](references/model_variations_versions.md) - create, list, download, inspect, and delete variation versions.
- [Files](references/files.md) - inbox uploads, resumable uploads, directory compression behavior.
- [Forums](references/forums.md) - global discussion forums, topics, and comments.
- [Benchmarks](references/benchmarks.md) - benchmark auth/init, task push/run/status/download/log/model flows, benchmark topics.
- [Configuration](references/configuration.md) - config file, default path, proxy, default competition.
- [Authentication](references/auth.md) - OAuth login, access token printing, revocation, token/key sources.
- [Quota](references/quota.md) - weekly GPU/TPU accelerator quota.
- [Search](references/search.md) - unified cross-content search over competitions, datasets, notebooks, models, users, and discussions.

## Operating Guidance

- Read only the reference needed for the user's task.
- Prefer `kaggle <group> --help` or `kaggle <group> <command> --help` when a flag
  is uncertain in the installed CLI.
- For metadata files, prefer the relevant `init` command to generate a starter
  file before editing it.
- Do not invent commands that are not listed in this skill. If live `--help`
  output differs, report it as a version-specific difference.
- For production, `NEW_SCRIPT`, `QUEUED`, and `RUNNING` are nonterminal. Do not
  resubmit until the current run is terminal and canonical progress is checked.
- Never print API tokens or credentials, or use token-printing commands.

## Rationalizations

| Rationalization | Reality |
|---|---|
| "The GitHub poll timed out, so Kaggle stopped." | The adapter stops polling; the remote kernel may remain queued or running. |
| "No `.log` means training did not start." | It means no log file was retrieved; inspect status and canonical checkpoint evidence. |
| "Another push will unstick the queue." | The accepted submission may still start; another push can create a competing version. |
| "Delete cancels just this version." | `kaggle kernels delete` removes the whole kernel, not one version. |

## Red Flags

- [ ] A second production push while Kaggle reports `NEW_SCRIPT`, `QUEUED`, or `RUNNING`.
- [ ] Treating poll timeout or missing logs as proof of terminal status.
- [ ] Reporting training progress without valid checkpoint and pointer evidence.
- [ ] Printing credentials, bypassing the workflow with a production push, or deleting the kernel to stop one version.
