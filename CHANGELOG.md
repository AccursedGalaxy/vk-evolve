# Changelog

All notable changes to `vk-evolve` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial project scaffold, commit/CI hygiene workflows, and MIT license.
- Phase 0 hardware/Vulkan baseline and `whisper.cpp` per-shader profiling scripts (`benchmarks/`, `results/phase0-whisper-baseline.md`).
- Phase 1 standalone `flash_attn` Vulkan compile, validation, CPU-reference verification, and GPU timestamp benchmark harness (`harnesses/flash_attn/`).
- Phase 2 RDNA 2 `flash_attn.comp` + `ggml-vulkan.cpp` optimization patch and end-to-end `whisper.cpp` verification (`results/phase2-flash-attn-rdna2.patch`, `results/phase2-flash-attn-results.md`).
- Guarded GPU benchmark runner (`benchmarks/safe_gpu_run.sh`) blocking unfiltered `test-backend-ops` runs with thermal and timeout watchdogs.
- Unified `llama.cpp` RDNA 2 `flash_attn` patch and results (`results/llama-flash-attn-rdna2.patch`, `results/llama-flash-attn-rdna2.md`) delivering 1.76x–2.20x speedups on `hsk=64/128` F16 and Q8_0 prefill.
