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

If you used AI tools while preparing a PR, note it in the pull request description and state how you verified the changes locally (tests, validation layers, and hardware benchmarks). Keep commit messages focused on what changed and why.

## Versioning

Pre-1.0 releases use `0.x.y` Semantic Versioning (`0.minor` for milestones or breaking harness changes, `0.minor.patch` for fixes and new benchmark results). Tag releases with annotated tags (`git tag -a v0.1.0 -m "v0.1.0"`) and update `CHANGELOG.md`.

## Code discipline

Write only what the current task needs, without speculative abstractions, wrapper layers, or unused config flags. Keep comments brief and focused on non-obvious invariants or hardware behavior. Verify every change locally with real builds, validation layers, and hardware runs.

## Shader and benchmark rules

1. Save a reproducible stock baseline on the same GPU and driver before submitting an optimization.
2. Every shader candidate must pass CPU-reference numeric tolerance checks and Vulkan validation layers with zero errors.
3. Record the GPU model, driver or Mesa version, commit SHA, and exact command in `results/`.

## Test one patch

Use the [patch feedback form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=patch-feedback.yml) for failures, neutral runs and improvements. Stock `llama.cpp` tools are enough. Keep patched runs out of the stock leaderboard.

### Review a submission offline

Build from source to use `compare`. Ask for the raw `llama-bench -o json` files in run order. The second pair is optional.

```bash
vk-evolve compare stock-1.json patched-1.json --reverse patched-2.json stock-2.json
```

Add `--json` to keep both pairs of rates and spreads. The command checks the recorded build, model, hardware, settings, test shapes and sample counts. Verify the patch and model hashes, driver and clocks separately. The JSON cannot establish which library was loaded.

Read each workload and depth separately. With fewer than three samples per run, overlapping mean ± one standard deviation ranges or a change in direction, repeat the affected case before citing a gain. This is a screening rule. Even a consistent difference can be too small to matter. The [RX 9070 runs](results/llama-rdna4-ab.md) illustrate why a single +5.64% result needed a repeat.

For a separate profiling log, inspect block boundaries first. In the [Windows B580 submission](https://github.com/AccursedGalaxy/vk-evolve/issues/53#issuecomment-7751110432), two prompt blocks and one warmup preceded 32 generated tokens. `vk-evolve profile --log perf.log --skip-blocks 3` reproduces the 34.7% Q4_K share. Use the same offset with `recommend --profile-log perf.log`. Other logs can have a different layout.

Before starting a new patch, check open upstream work on that operation. For example, [llama.cpp #32470](https://github.com/ggml-org/llama.cpp/pull/32470) already tunes Windows Xe2 Q4_K generation. A B580 test should compare its change on the same base, track `m=11008 n=1 k=2048` separately and report `tg128` at both depths. A faster operation alone does not establish a model speedup.
