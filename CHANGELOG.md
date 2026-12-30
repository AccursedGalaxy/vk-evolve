# Changelog

Notable changes to `vk-evolve` are recorded here. This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-30

### Added
- `vk-evolve recommend` matches your GPU to `llama.cpp` and `whisper.cpp` patches in `patches/manifest.json`. Use `--profile-log` to rank matches by measured GPU time or `--doctor-json` to work from a saved hardware report. `doctor` now reports GPU architecture when known and Vulkan BF16 extension support.
- `vk-evolve recommend --repo llama.cpp --checkout <path>` checks which patches apply without changing your files. It flags changes that appear to be present already and tries a port if the original patch doesn't fit. Without a checkout, it marks matches as unchecked and omits patch commands.
- Seven [experimental ports](https://github.com/AccursedGalaxy/vk-evolve/blob/v0.3.0/results/llama-2a9fb59-ports.md) target `llama.cpp` at `2a9fb59`. Only the dense prefill port has timings on this revision. On one RX 6800 XT with Qwen2.5-3B Instruct Q4_K_M, prompt throughput rose 10.2% to 14.0%. Token generation was 0.3% to 0.8% slower on average.

### Community benchmarks
- The [leaderboard](https://github.com/AccursedGalaxy/vk-evolve/tree/v0.3.0/results/leaderboard#throughput-with-4096-tokens-in-context) compares prompt and generation throughput with an empty context and with 4,096 tokens cached. It shows sample counts and percentage changes for matched runs, including the [RX 9070 results](https://github.com/AccursedGalaxy/vk-evolve/pull/47) that @katalystnord contributed before v0.2.1.
- @dosermen contributed [Windows benchmarks and a Vulkan profile for the Intel Arc B580](https://github.com/AccursedGalaxy/vk-evolve/issues/53). One Q4_K matrix-vector shape accounted for 34.7% of logged GPU time during generation.
- @KKBK-233 contributed the [Windows Arc A770 baseline](https://github.com/AccursedGalaxy/vk-evolve/pull/64) and a [K/V staging patch for masked Flash Attention](https://github.com/AccursedGalaxy/vk-evolve/pull/65). On one A770 running `llama.cpp` at `cc69a1f76`, the patch raised throughput for a 2,048-token prompt with 4,096 tokens cached by 33.7% (35.5% in reverse order). Stock with Flash Attention off was faster still.

### Changed
- Linux and Windows archives now include the manifest, patches, benchmark reports, benchmark guard and profiling skill. The release workflow extracts both archives and runs the bundled CLI against the pinned checkout before publishing.
- [`llama.cpp` merged the AMD scalar Flash Attention optimization](https://github.com/ggml-org/llama.cpp/pull/34153) on December 19. Builds containing `50e24fd` already include it.
- CI flags missing verification details on pull requests that touch code, patches, skills or results. The owner can request a review with `/forge review` after a core CI check passes.

### Fixed
- `profile` skips negative and non-finite timing totals, ignores invalid GFLOPS values and breaks timing ties by name.
- `bench` rejects imports with mismatched timing and throughput sample counts or an average outside the sample range after allowing for rounding.
- Patch files keep LF line endings on Windows so Git can apply them even with `core.autocrlf=true`.

## [0.2.1] - 2026-12-14

### Fixed
- The Linux benchmark guard stops workers in the same process group when a run times out, overheats or gets interrupted. It also cleans up workers left behind when the parent exits.
- Flash Attention timings require Vulkan validation and a CPU reference check. Use `eval -- --iters 0` to run both checks without timing the shader. The harness no longer accepts `--no-verify`. A sweep exits with an error if no candidate passes.
- Benchmark imports reject mixed settings and duplicate tests. A/B comparisons check that both builds used matching settings and sample counts. The leaderboard rejects mislabeled tests.
- On systems with multiple GPUs, `bench` rejects ambiguous device names. Linux power profiles appear only when one AMD card matches the selected GPU's PCI vendor and device IDs.
- Windows downloads use `zip` 9.7.3. The extraction test covers compressed files and paths that would escape the destination folder.

## [0.2.0] - 2026-12-10

All measured numbers below are from a single AMD Radeon RX 6800 XT on Mesa RADV.

### Added
- `vk-evolve bench` command to download and cache pinned `ggml-org/llama.cpp` `b13132` Vulkan builds (Linux and Windows, x64 and arm64) and `Qwen2.5-3B-Instruct-Q4_K_M.gguf` with SHA-256 verification, run the standard `-fa 1 -p 512,2048 -n 128 -d 0,4096` suite plus an optional 1-rep `GGML_VK_PERF_LOGGER=1` pass, and export schema v2 leaderboard JSON.
- `vk-evolve bench --compare <other-llama-bench>` for back-to-back A/B `llama-bench` runs with cooldown pacing, power-profile drift checks, a delta table, JSON export, and a copy-pasteable Markdown summary (with a low-sample warning when `-r < 3`).
- Zero-CLI benchmark submission path: `.github/ISSUE_TEMPLATE/benchmark-submission.yml`, `vk-evolve bench --from-json <bench.json> --driver <ver> [--perf-log <log>]` importer, and schema v2 leaderboard validation and two-table rendering (`results/leaderboard/`).
- `llama.cpp` RDNA 2 token generation (`tg128`) patch and report (`results/llama-tg128-rdna2.patch`, `results/llama-tg128-rdna2.md`) gating `DMMV_WG_SIZE_LARGE` and float-dequant preference to `AMD_RDNA2`: +5.51% to +5.88% (`COMPUTE`) and +4.96% to +5.29% (`auto`) on `Q4_K_M`, +5.66% to +6.00% on `Q4_0`, and +1.80% to +1.89% on `Q8_0`, with `pp512` neutral (-0.44% to +0.12%).
- `whisper.cpp` standalone decoder patches and locked-clock isolated benchmarks (`results/whisper-decoder-split.md`, `results/whisper-norm-mul-add.patch`, `results/whisper-batch-n-mul-mat-add.patch`): fused `NORM_MUL_ADD` (`whisper-bench` Total -14.1% `base.en` / -8.3% `large-v3-turbo-q5_0`; end-to-end `whisper-cli` Total -3.4% / -1.8%) and Batch-N `MUL_MAT_ADD` (`whisper-bench` Batchd -7.8% / -6.4%; `whisper-cli` Batchd -5.4% / -5.0%). Both patches touch cross-vendor `ggml-vulkan` paths and are untested outside RDNA 2.
- RDNA 3 `Q6_K` cooperative-matrix A/B test kit (`results/llama-rdna3-q6k-ab-kit.md`, `results/llama-rdna3-q6k-baseline.md`, `results/llama-rdna3-q6k-loop-prefetch.patch`, `results/llama-rdna3-q6k-full-bm128.patch`) and RDNA 3 `bf16` `MUL_MAT` slowdown audit (`results/llama-rdna3-bf16-audit.md`).

### Changed
- Rebased `results/llama-prefill-rdna2.patch` onto `ggml_vk_amd_large_tile_supported` and refreshed RX 6800 XT benchmarks on `efa8709` (+14.4% `pp512`, +12.7% `pp2048`, +11.5% `pp4096`).
- Added `test-backend-ops perf`/`grad` crash guards in `benchmarks/safe_gpu_run.sh` and added `cargo clippy --all-targets -- -D warnings` to CI.

## [0.1.1] - 2026-12-09

### Added
- `vk-evolve leaderboard validate` and `vk-evolve leaderboard render` subcommands plus `.github/workflows/leaderboard.yml` CI gate.
- `llama.cpp` RDNA 2 quantized prefill (`mul_mmq`) optimization report and patch (`results/llama-prefill-rdna2.md`, `results/llama-prefill-rdna2.patch`), with +14.4% `pp512`, +16.5% `Q4_K`, +30.2% `Q5_K`, +24.9% `Q6_K`, and 2.04x to 2.20x small-batch `n=16/32` speedups.
- `--gpu <index>` flag and `GGML_VK_VISIBLE_DEVICES` / discrete-GPU selection for `vk-evolve profile --export`.
- Pinned `rust-version = "1.88"` in `Cargo.toml` so older Rust toolchains report the minimum required version clearly.

### Changed
- Cap exported leaderboard `by_signature` arrays to the top 50 op signatures to keep community PRs compact.
- `harnesses/flash_attn/eval.sh` now checks for `build/whisper.cpp` shader headers and prints setup instructions when missing.
- Updated `README.md` with prebuilt release binary links, `mul_mmq` prefill results, and `eval`/`sweep` prerequisites.

## [0.1.0] - 2026-12-09

### Added
- Initial project scaffold, commit and CI checks, and MIT license.
- Phase 0 hardware/Vulkan baseline and `whisper.cpp` per-shader profiling scripts (`benchmarks/`, `results/phase0-whisper-baseline.md`).
- Phase 1 standalone `flash_attn` Vulkan compile, validation, CPU-reference verification, and GPU timestamp benchmark harness (`harnesses/flash_attn/`).
- Phase 2 RDNA 2 `flash_attn.comp` and `ggml-vulkan.cpp` patch with end-to-end `whisper.cpp` verification (`results/phase2-flash-attn-rdna2.patch`, `results/phase2-flash-attn-results.md`).
- Guarded GPU benchmark runner (`benchmarks/safe_gpu_run.sh`) that blocks unfiltered `test-backend-ops` runs and adds thermal and timeout watchdogs.
- Unified `llama.cpp` RDNA 2 `flash_attn` patch and results (`results/llama-flash-attn-rdna2.patch`, `results/llama-flash-attn-rdna2.md`), with 1.76x to 2.20x speedups on `hsk=64/128` F16 and Q8_0 prefill.
- Whisper decoder optimization patches and ablation report (`results/whisper-decoder-full.patch`, `results/whisper-decoder-graph-scale.patch`, `results/whisper-decoder-results.md`), with 1.23x to 1.39x end-to-end speedups.
- Rust `vk-evolve` CLI (`doctor`, `profile`, `eval`, `sweep`) and community GPU leaderboard (`results/leaderboard/`).
