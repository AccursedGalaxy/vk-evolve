# vk-evolve

Vulkan profiler, capability diagnostics, and verified speedup patch registry for `ggml-vulkan`, built and tested on `llama.cpp` and `whisper.cpp` (with LM Studio, Ollama, and `stable-diffusion.cpp` as `ggml-vulkan` integration targets) on consumer AMD Radeon, Intel Arc, and handheld or APU GPUs.

## Use with a coding agent

Install the skill for Claude Code, Codex, OpenCode, or Antigravity:

```bash
npx skills add AccursedGalaxy/vk-evolve
```

Or point your agent directly at this repo (or [`skills/vk-evolve/SKILL.md`](skills/vk-evolve/SKILL.md)) and paste:

```text
Use vk-evolve (https://github.com/AccursedGalaxy/vk-evolve) to diagnose slow Vulkan inference. Check the CLI version, profile my workload and run recommend with --repo and --checkout on my source tree. Keep my installed build as a control. Test compatible patches in a separate copy with Vulkan validation and same-commit benchmarks. Leave my checkout and power settings alone.
```

`vk-evolve` prints ground-truth Vulkan hardware facts, structured JSON, GPU- and workload-matched patches from [`patches/manifest.json`](patches/manifest.json), and A/B benchmark diffs. Your agent handles OS setup and local source builds.

[`llama.cpp` merged our AMD RDNA Flash Attention optimization](https://github.com/ggml-org/llama.cpp/pull/34153) on December 19, 2026. Vulkan builds that include [`50e24fd`](https://github.com/ggml-org/llama.cpp/commit/50e24fd01401215f3d090d3dc639d6c242d7de1c) already have it.

In our [original RX 6800 XT benchmarks](results/llama-flash-attn-rdna2.md), prompt throughput rose **18.2% to 19.1%** for 8,192-token prompts on Qwen2.5-3B Instruct (`Q4_K_M`). Token generation was roughly unchanged.

About 27% of PC GPUs are AMD Radeon or Intel Arc, alongside handhelds like the Steam Deck and ROG Ally and unified-memory APUs. On those systems, Vulkan is often the most practical backend for local inference, and the default shaders are frequently under-tuned.

## Measured results (AMD RX 6800 XT / RDNA 2, Mesa RADV)

On the RX 6800 XT, the percentages show changes in `llama.cpp` throughput (higher is better) and `whisper.cpp` runtime (lower is better).

A contributor [tested five `llama.cpp` patches on an RX 9070 (RDNA 4)](results/llama-rdna4-ab.md). All five builds passed the `FLASH_ATTN_EXT` and `MUL_MAT` checks against the CPU reference. None showed a repeatable end-to-end speedup on that card. One Flash Attention result (`pp512@d4096`, +5.6%) varied about as much as the apparent gain and wasn't rerun.

Some RX 9070 workloads skipped the modified code paths. The tests excluded the RDNA 2 decode patch (`llama-tg128-rdna2.patch`).

| Target | Optimization | Measured result | Status / proof |
| --- | --- | --- | --- |
| `llama.cpp` Flash Attention (`f16` / `q8_0` KV) | Wave32 scalar `Q_IN_REGS`, `exp2()`, and `fma()` | 1.76x to 2.20x for the `FLASH_ATTN_EXT` prefill op. End-to-end prompt throughput rose 6% to 19%. `tg128` changed by -0.1% to +0.7%. | [Merged in #34153](https://github.com/ggml-org/llama.cpp/pull/34153) · [Report](results/llama-flash-attn-rdna2.md) · [Original patch](results/llama-flash-attn-rdna2.patch) |
| `llama.cpp` quantized prefill (`mul_mmq`) | `128x64`/`128x128` RDNA 2 tiles, bank-conflict-free LDS indexing, `Q5_K`/`Q6_K` `BK_STEP=2`, `split_k` | +14.4% `pp512`, +12.7% `pp2048`, +11.5% `pp4096` (`efa8709`); `tg128` neutral (-0.1%). Historical `756aea7` op breakdown: +16.5% `Q4_K`, +30.2% `Q5_K`, 2.04x to 2.20x small-batch `n=16/32`, `Q4_0` unchanged (+0.2%) | Verified (CPU-ref, 0 val errors) · [Report](results/llama-prefill-rdna2.md) · [Patch](results/llama-prefill-rdna2.patch) |
| `llama.cpp` MoE prefill (`MUL_MAT_ID`) | `MUL_MAT_ID` `BK_STEP=4`, bank-conflict-free LDS indexing, `AMD_RDNA2`-only `128x64` integer-dot tile | `OLMoE-1B-7B` (`Q4_K_M`, `COMPUTE` clocks): +7.84% `pp2048` / +9.10% `pp512` (`d=0`); +5.41% `pp2048` / +4.72% `pp512` (`d=4096`); `MUL_MAT_ID` op time -12.0% (`q4_K` down -20.9%); `tg128` neutral (+0.06% / +0.02%) | Verified (CPU-ref, 0 val errors) · [Report](results/llama-moe-rdna2.md) · [Patch](results/llama-moe-rdna2.patch) |
| `llama.cpp` token generation (`tg128`) | `AMD_RDNA2`-only `DMMV_WG_SIZE_LARGE` (`m <= 4096 && k >= 4096`) and float-dequant preference (`n == 1`, `k < 4096` or `Q4_K`) | `Q4_K_M`: +5.51% to +5.88% (`COMPUTE`), +4.96% to +5.29% (`auto`); `Q4_0`: +5.66% to +6.00% (`auto`); `Q8_0`: +1.80% to +1.89% (`auto`); `pp512` neutral (-0.44% to +0.12%) | Verified (CPU-ref, 0 val errors) · [Report](results/llama-tg128-rdna2.md) · [Patch](results/llama-tg128-rdna2.patch) |
| `whisper.cpp` decoder self-attention | Fold `Q`/`K` scale into `flash_attn_ext` (scale fold only) | About -2.8% to -5.4% on decode and batched decode | Open PR [`ggml-org/whisper.cpp#4244`](https://github.com/ggml-org/whisper.cpp/pull/4244) · [Patch](results/whisper-decoder-graph-scale.patch) |
| `whisper.cpp` fused `NORM_MUL_ADD` | Fuse `NORM + MUL (+ ADD)` with 1D broadcast bias and `subgroupAdd` reduction | `whisper-bench` Total -14.1% (`base.en`) / -8.3% (`large-v3-turbo-q5_0`), Decode -17.2% / -12.7%; `whisper-cli` Total -3.4% / -1.8% (locked `COMPUTE` clocks) | Verified (0 val errors, 14/14 ctest) · [Split](results/whisper-decoder-split.md) · [Patch](results/whisper-norm-mul-add.patch) |
| `whisper.cpp` Batch-N `MUL_MAT_ADD` | Extend `mul_mat_vec` bias and residual fusion to small batches (`ne[1] <= max_cols`) | `whisper-bench` Batchd -7.8% (`base.en`) / -6.4% (`large-v3-turbo-q5_0`); `whisper-cli` Batchd -5.4% / -5.0%; `Decode` neutral (locked `COMPUTE` clocks) | Verified (0 val errors, 14/14 ctest) · [Split](results/whisper-decoder-split.md) · [Patch](results/whisper-batch-n-mul-mat-add.patch) |

Scope and limits across these patches:

- `llama-prefill-rdna2.patch`: the `mul_mmq.comp` indexing and `BK_STEP=2` changes affect all devices running integer-dot `mul_mmq`, and `ggml_vk_amd_large_tile_supported` applies to discrete non-GCN AMD GPUs with `integer_dot_product` and without `coopmat_support`. `Q4_0` stays on the medium `64x64` tile (+0.2%, within noise).
- `llama-moe-rdna2.patch`: `BK_STEP=4` for `MUL_MAT_ID`, bank-conflict-free LDS indexing in `mul_mmq.comp`, and dropping dense `Q5_K`/`Q6_K` `BK_STEP` from `4` to `2` in `mul_mmq_shmem_types.glsl` affect every GPU running integer-dot `mul_mmq` (shared-memory limits still gate larger tiles in `ggml_vk_matmul_int_shmem_support`), while the `128x64` `l_warptile_mmqid_int*` tile is gated strictly to `AMD_RDNA2`. The RX 6800 XT results cover `OLMoE-1B-7B-0125-Instruct-Q4_K_M` at locked `COMPUTE` clocks. Dense prefill, `auto` clocks and other quantizations remain untested on that card. The `efa8709` source indicates that the RX 9070 uses a different MoE path. This patch targets stock `efa8709` and does not apply cleanly on top of `llama-prefill-rdna2.patch`.
- `llama-tg128-rdna2.patch`: gated to `AMD_RDNA2` only. End-to-end decode gains are measured on `Qwen2.5-3B-Instruct` in `Q4_K_M`, `Q4_0`, and `Q8_0` (both `d=0` and `d=4096`); applying the same float-dequant heuristic to `OLMoE-1B-7B-0125-Instruct-Q4_K_M` (`COMPUTE` clocks) also improved MoE `tg128` by +1.93% (`d=0`) and +1.12% (`d=4096`).
- `whisper-norm-mul-add.patch` and `whisper-batch-n-mul-mat-add.patch`: both touch cross-vendor `ggml-vulkan` paths and have only been measured on RX 6800 XT. An earlier fourth change (`whisper-q50-mmvq-bypass.patch`, included in the combined `auto`-clock run in [results/whisper-decoder-results.md](results/whisper-decoder-results.md)) was dropped after isolated locked-clock testing in [results/whisper-decoder-split.md](results/whisper-decoder-split.md) measured 0.0% on `Decode` and +3.9% slower `Batchd` on `large-v3-turbo-q5_0`.

## RDNA 3 audits and A/B kits (awaiting hardware runs)

- RDNA 3 `Q6_K` cooperative-matrix A/B test kit ([kit](results/llama-rdna3-q6k-ab-kit.md), [baseline](results/llama-rdna3-q6k-baseline.md), [Patch A](results/llama-rdna3-q6k-loop-prefetch.patch), [Patch B](results/llama-rdna3-q6k-full-bm128.patch)): two standalone `git apply` patches against stock `llama.cpp` `efa8709` targeting `mul_mmq_cm1.comp` (`KSCALES == 2`) loop overhead and `AMD_RDNA3`-only `BM=128` tiling. Verified statically with `glslc` and `spirv-val` (0 errors across all 6 variants); no runtime speedup is claimed before an RX 7900 XTX run.
- RDNA 3 Vulkan `bf16` `MUL_MAT` slowdown audit ([report](results/llama-rdna3-bf16-audit.md)): analysis of a third-party RX 7900 XTX (Mesa RADV 25.2.8) profiling dataset from `ggml-org/llama.cpp#34180`, where Vulkan `bf16` `MUL_MAT` ran 4.6x to 5.8x slower than ROCm WMMA and accounted for 49.4% to 52.8% of logged Vulkan `MUL_MAT` time in `Q6_K` and `Q8_0` models.

## Quickstart

The patch workflow requires **vk-evolve 0.3.0 or later** and Git. Check the version of the binary you actually run. The v0.2.1 download supports profiling but lacks `recommend`.

Use a matching Linux or Windows archive from [GitHub Releases](https://github.com/AccursedGalaxy/vk-evolve/releases). Extract the whole archive and add its directory to your PATH. If the matching release isn't available, build from this checkout with Rust 1.88+.

```bash
cargo build --release --locked
./target/release/vk-evolve --version
./target/release/vk-evolve recommend --help
```

On Windows use `.\target\release\vk-evolve.exe`. Use the same binary for the commands below. If you have neither a matching binary nor Rust, use the stock benchmark below and keep your installed build.

### 1. Benchmark a GPU (`bench`, or stock `llama-bench`)

You can run the standard `Qwen2.5-3B-Instruct-Q4_K_M` Vulkan benchmark without installing `vk-evolve` at all, using an official [`ggml-org/llama.cpp` Vulkan release](https://github.com/ggml-org/llama.cpp/releases):

```bash
llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 -o json > bench.json
```

Paste `bench.json` into the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml) to add your GPU to the table.

If you prefer one command that fetches and caches the pinned official `llama.cpp` Vulkan binary and model (with SHA-256 checks), probes Vulkan capabilities, and writes a shareable JSON file:

```bash
# Auto-downloads pinned llama.cpp + Qwen2.5-3B-Instruct-Q4_K_M on first run
vk-evolve bench

# Or use a local llama-bench binary and GGUF model
vk-evolve bench --llama-bench ./llama-bench --model ./qwen2.5-3b-instruct-q4_k_m.gguf

# Back-to-back A/B comparison against a patched llama-bench build from the same commit
vk-evolve bench --llama-bench ./stock/llama-bench --compare ./patched/llama-bench --model ./qwen2.5-3b-instruct-q4_k_m.gguf
```

### 2. Check your GPU and match patches (`doctor` and `recommend`)

Reads your installed Vulkan driver (`libvulkan.so.1` or `vulkan-1.dll`) directly to report VRAM, ReBAR and 256 MiB BAR1 limits, subgroup sizes, `VK_KHR_cooperative_matrix`, `VK_KHR_shader_bfloat16`, and software-renderer fallbacks, then matches your GPU against [`patches/manifest.json`](patches/manifest.json):

```bash
vk-evolve doctor
vk-evolve recommend
vk-evolve recommend --repo llama.cpp --checkout ../llama.cpp --profile-log vk-perf.log --json
```

Pass the root of your Git checkout. Git checks the working files, including local edits, without applying patches or switching revisions. Without `--checkout`, the list contains **unchecked GPU matches**. With it, inspect `applicable_patches` and `skipped_patches`. A reverse check can flag a patch already present. A clean apply still needs correctness tests and timing.

Use the returned `patch_path` from the same release. The [seven ports for llama.cpp 2a9fb59](patches/llama.cpp/2a9fb59) are experimental. On that revision, the [RX 6800 XT prefill test](results/llama-2a9fb59-ports.md) measured 10.2% to 14.0% higher prompt throughput on Qwen2.5-3B Q4_K_M. Token generation showed no gain. Benchmark a separate copy at your current revision and compare against your installed build before changing versions. For offline analysis, save `vk-evolve doctor --json > doctor.json` on the target machine and add `--doctor-json doctor.json` to the recommendation command.

### 3. Find bottlenecks (`profile`)

Runs a `whisper.cpp` or `llama.cpp` command with `GGML_VK_PERF_LOGGER=1` (or reads a saved log) and ranks op families by GPU time. On multi-GPU or iGPU+dGPU machines, `--export` respects `GGML_VK_VISIBLE_DEVICES` and prefers discrete hardware GPUs by default, or you can pass `--gpu <index>` from `vk-evolve doctor`:

```bash
# Run live with cooldown pacing and export a leaderboard JSON
vk-evolve profile \
  --workload whisper-large-v3-turbo-q5_0 \
  --export results/leaderboard/my-gpu.json \
  -- whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin -f samples/jfk.wav -t 8

# Or analyze a saved GGML_VK_PERF_LOGGER=1 log (pass --gpu if you have multiple GPUs)
vk-evolve profile --log runs/perf_bench_turbo_final.log --gpu 0
```

### 4. Verify and tune shaders (`eval` / `sweep`)

Each shader candidate has to compile to SPIR-V, pass Vulkan validation (`val_errors=0`) with zero NaN or Inf values, and match the FP64 CPU reference before its timing counts.

`eval` and `sweep` require Linux, `bash`, `g++`, `glslc`, Vulkan development headers and `VK_LAYER_KHRONOS_validation`. The harness reads shader headers from a local `whisper.cpp` checkout at `build/whisper.cpp`. Use the harness from the same version as the CLI. Older harnesses omit the `verified=1` field that confirms the CPU check ran.

```bash
# One-time setup for shader includes
git clone https://github.com/ggml-org/whisper.cpp build/whisper.cpp

# Evaluate a candidate flash_attn.comp
vk-evolve eval path/to/flash_attn.comp

# Sweep Wave32/Wave64 and tile configs with cooldown pacing
vk-evolve sweep --shape llama128 --cooldown 2
```

## Community GPU leaderboard

With [4,096 tokens already in context](results/leaderboard/README.md#throughput-with-4096-tokens-in-context), prompt throughput for 2,048 tokens was 19% to 30% lower than with an empty context. Generation throughput fell by 5% to 10%. The RX 9070 results used 10 samples per test at each depth. The RX 6800 XT and Arc B580 results used three each.

Matrix multiplication took the largest share of GPU time in all three full profiles. During [generation on the Arc B580](docs/gpus/intel-arc-and-apus.md#arc-b580-on-windows), one Q4_K matrix-vector shape accounted for 34.7% of logged GPU time.

If you have an AMD RX 6000, RX 7000, or RX 9000 GPU, Steam Deck, ROG Ally, Strix Halo, or Intel Arc GPU, run stock `llama-bench` (or `vk-evolve bench`) and submit the JSON through the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml) or a PR in [`results/leaderboard/`](results/leaderboard/README.md).

## Guides and agent index

- [Troubleshooting slow Vulkan](https://accursedgalaxy.github.io/vk-evolve/docs/troubleshooting-slow-vulkan.html): BAR1/ReBAR limits, software fallbacks, Linux `amdgpu` clocks, Arc A770 4K context drops, and RDNA 3 `bf16` gaps.
- [ggml-vulkan profiling handbook](https://accursedgalaxy.github.io/vk-evolve/docs/ggml-vulkan-profiling.html): `GGML_VK_PERF_LOGGER=1`, op-to-shader mapping, `RADV_DEBUG=shaderstats`, and safe validation.
- GPU guides: [AMD RDNA 2](https://accursedgalaxy.github.io/vk-evolve/docs/gpus/amd-rdna2.html), [AMD RDNA 3](https://accursedgalaxy.github.io/vk-evolve/docs/gpus/amd-rdna3.html), [Intel Arc and AMD APUs](https://accursedgalaxy.github.io/vk-evolve/docs/gpus/intel-arc-and-apus.html).
- Machine-readable index and reusable coding-agent skill: [`llms.txt`](llms.txt) and [`skills/vk-evolve/SKILL.md`](skills/vk-evolve/SKILL.md).

## Repository layout

- `src/`: Rust CLI (`doctor`, `recommend`, `bench`, `profile`, `eval`, `sweep`, `leaderboard`).
- `patches/`: machine-readable patch registry (`patches/manifest.json`) embedded into the CLI.
- `docs/`: profiling handbook, per-GPU guides, and GitHub Pages config.
- `skills/`: installable agent skill (`skills/vk-evolve/SKILL.md`).
- `harnesses/`: C++ Vulkan micro-benchmarks that compile, validate, verify against CPU reference, and time individual shaders.
- `benchmarks/`: baseline scripts and the guarded GPU runner (`safe_gpu_run.sh`).
- `results/`: upstream patches, benchmark reports, and community entries under `leaderboard/`.
- `notes/`: hardware baselines and RDNA 2 / Vulkan notes.

## Rules for every run

No timing counts without `validation=on`, `val_errors=0`, `non_finite=0`, and a passing CPU-reference check. Micro-benchmark gains are confirmed end-to-end in `whisper.cpp` or `llama.cpp` before being reported. Sweeps and `test-backend-ops` runs use narrow shape filters and cooldown pacing to avoid GPU power spikes.
