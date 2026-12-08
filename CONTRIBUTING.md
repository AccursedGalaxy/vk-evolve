# Contributing to `vk-evolve`

## Local Setup

Enable the repository git hooks once after cloning:

```bash
git config core.hooksPath .githooks
```

## Branching & Pull Requests

- Default branch is `main`.
- Create short-lived branches per task: `feat/<topic>`, `fix/<topic>`, `perf/<topic>`, `bench/<topic>`, `docs/<topic>`.
- Open a pull request and **squash-merge** into `main` so each change lands as a single atomic commit. Delete the branch after merging.

## Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<optional-scope>): <imperative summary <= 72 chars>
```

Allowed types: `feat`, `fix`, `perf`, `bench`, `refactor`, `test`, `docs`, `chore`, `ci`, `build`, `revert`.

Examples:
- `bench(whisper): record RDNA 2 stock Vulkan baseline`
- `feat(harness): add glslc compile and validation check`
- `perf(conv1d): tile input window in shared memory`

### Clean History Policy
- Keep commit messages focused strictly on what changed and why.
- Do not include tool/AI attribution lines or `Co-Authored-By:` trailers for assistants. Both `.githooks/commit-msg` and CI enforce this automatically.

## Versioning

- Pre-1.0 releases use `0.x.y` Semantic Versioning (`0.minor` for milestones or breaking harness changes, `0.minor.patch` for fixes and new benchmark results).
- Tag releases with annotated tags (`git tag -a v0.1.0 -m "v0.1.0"`) and update `CHANGELOG.md`.

## Code Discipline

- Write only what is needed for the current phase. Avoid speculative abstractions, wrapper layers, or unused config knobs.
- Keep comments brief and focused on non-obvious invariants or hardware behavior.
- Every change must be verified locally with real builds, validation layers, and hardware runs.

## Shader & Benchmark Rules

1. **Baseline first:** Never submit an optimization without a saved, reproducible stock baseline on the same GPU and driver.
2. **Correctness first:** Every shader candidate must pass CPU-reference numeric tolerance checks and Vulkan validation layers with zero errors.
3. **Record environment:** Include GPU model, driver/Mesa version, commit SHA, and exact command in `results/`.
