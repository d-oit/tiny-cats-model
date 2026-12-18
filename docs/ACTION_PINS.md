# Pin GitHub Actions to commit SHAs (issue #252)

Every external `uses:` reference in `.github/workflows/` and `.github/actions/`
must point at a full 40-character commit SHA. A moving tag such as `@v7` can
change between runs of the same experiment, which makes CI and training runs
non-reproducible. Keep the intended release as a comment:

```yaml
- uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7
```

Local actions (`uses: ./.github/actions/...`) are valid as-is. Docker
references must use an `@sha256:` digest.

## Check

```bash
python scripts/check_action_pins.py
```

CI runs this check in the `Lint` job. `tests/test_action_pins.py` proves that a
moving tag fails and a full reviewed SHA passes.

## Update process

1. Pick the intended release tag, for example `v7`.
2. Resolve the tag to its commit SHA:

   ```bash
   git ls-remote https://github.com/actions/checkout 'refs/tags/v7' 'refs/tags/v7^{}'
   ```

   Use the peeled (`^{}`) commit if the tag is annotated.
3. Review the upstream changes between the old and new SHA.
4. Replace the SHA in every workflow, keep or update the `# vN` comment.
5. Run `python scripts/check_action_pins.py` and `bash scripts/quality-gate.sh`.

Do not use a moving tag to "fix" a failed run. Dependabot may open a SHA bump
PR; review it like any other dependency update.
