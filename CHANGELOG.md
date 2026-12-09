# Changelog

Notable changes to `vk-evolve` are recorded here. This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial project scaffold, commit and CI checks, and MIT license.
- Phase 0 hardware/Vulkan baseline and `whisper.cpp` per-shader profiling scripts (`benchmarks/`, `results/phase0-whisper-baseline.md`).
- Phase 1 standalone `flash_attn` Vulkan compile, validation, CPU-reference verification, and GPU timestamp benchmark harness (`harnesses/flash_attn/`).
- Phase 2 RDNA 2 `flash_attn.comp` and `ggml-vulkan.cpp` patch with end-to-end `whisper.cpp` verification (`results/phase2-flash-attn-rdna2.patch`, `results/phase2-flash-attn-results.md`).
- Guarded GPU benchmark runner (`benchmarks/safe_gpu_run.sh`) that blocks unfiltered `test-backend-ops` runs and adds thermal and timeout watchdogs.
- Unified `llama.cpp` RDNA 2 `flash_attn` patch and results (`results/llama-flash-attn-rdna2.patch`, `results/llama-flash-attn-rdna2.md`), with 1.76x to 2.20x speedups on `hsk=64/128` F16 and Q8_0 prefill.
- Whisper decoder optimization patches and ablation report (`results/whisper-decoder-full.patch`, `results/whisper-decoder-graph-scale.patch`, `results/whisper-decoder-results.md`), with 1.23x to 1.39x end-to-end speedups.
- Rust `vk-evolve` CLI (`doctor`, `profile`, `eval`, `sweep`) and community GPU leaderboard (`results/leaderboard/`).
