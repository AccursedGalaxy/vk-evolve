# Contributing to `vk-evolve`

## Local setup

Enable the repository git hooks once after cloning:

```bash
git config core.hooksPath .githooks
```

## Branching and pull requests

- Default branch is `main`.
- Create short-lived branches per task: `feat/<topic>`, `fix/<topic>`, `perf/<topic>`, `bench/<topic>`, `docs/<topic>`.
- Open a pull request and squash-merge into `main` so each change lands as one commit, then delete the branch.

## Commit messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional-scope>): <imperative summary <= 72 chars>
```

Allowed types: `feat`, `fix`, `perf`, `bench`, `refactor`, `test`, `docs`, `chore`, `ci`, `build`, `revert`.

Examples:
- `bench(whisper): record RDNA 2 stock Vulkan baseline`
- `feat(harness): add glslc compile and validation check`
- `perf(conv1d): tile input window in shared memory`

### Leaderboard-only PRs

External PRs that only add or update files under `results/leaderboard/` skip per-commit message checks in CI (so uploading a profile through the GitHub web UI works without extra setup) and are squash-merged into `main` with a Conventional Commit title.

### AI usage disclosure

If you used AI tools while preparing a PR, note it in the pull request description and state how you verified the changes locally (tests, validation layers, and hardware benchmarks). Keep commit messages focused on what changed and why. If you enabled `.githooks` locally and need to include a tool trailer, set `SKIP_ATTRIBUTION_CHECK=1`.

## Versioning

Pre-1.0 releases use `0.x.y` Semantic Versioning (`0.minor` for milestones or breaking harness changes, `0.minor.patch` for fixes and new benchmark results). Tag releases with annotated tags (`git tag -a v0.1.0 -m "v0.1.0"`) and update `CHANGELOG.md`.

## Code discipline

Write only what the current task needs, without speculative abstractions, wrapper layers, or unused config flags. Keep comments brief and focused on non-obvious invariants or hardware behavior. Verify every change locally with real builds, validation layers, and hardware runs.

## Shader and benchmark rules

1. Save a reproducible stock baseline on the same GPU and driver before submitting an optimization.
2. Every shader candidate must pass CPU-reference numeric tolerance checks and Vulkan validation layers with zero errors.
3. Record the GPU model, driver or Mesa version, commit SHA, and exact command in `results/`.
