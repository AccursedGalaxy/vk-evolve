<div align="center">

# vk-evolve

Vulkan diagnostics, bottleneck profiling, and verified compute shader patches for `ggml-vulkan` on consumer AMD Radeon, Intel Arc, and handheld or APU GPUs.

[![Release](https://img.shields.io/github/v/release/AccursedGalaxy/vk-evolve?style=flat-square&color=1f6feb)](https://github.com/AccursedGalaxy/vk-evolve/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/AccursedGalaxy/vk-evolve/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/AccursedGalaxy/vk-evolve/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-484f58?style=flat-square)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-site%20%26%20guides-6e40c9?style=flat-square)](https://accursedgalaxy.github.io/vk-evolve/)

[Results](#measured-results-amd-rx-6800-xt-mesa-radv) · [Quickstart](#quickstart) · [Coding Agents](#use-with-a-coding-agent) · [Troubleshooting](https://accursedgalaxy.github.io/vk-evolve/docs/troubleshooting-slow-vulkan.html) · [Leaderboard](results/leaderboard/README.md) · [llms.txt](llms.txt)

</div>

> [!NOTE]
> [`llama.cpp` #34153](https://github.com/ggml-org/llama.cpp/pull/34153) merged our AMD RDNA Flash Attention optimization on December 19, 2026 ([`50e24fd`](https://github.com/ggml-org/llama.cpp/commit/50e24fd01401215f3d090d3dc639d6c242d7de1c)). Vulkan builds that include that commit already have it. In our [RX 6800 XT benchmarks](results/llama-flash-attn-rdna2.md), 8,192-token prompt throughput rose 18.2% to 19.1% on Qwen2.5-3B Instruct (`Q4_K_M`).

`vk-evolve` is built and tested on `llama.cpp` and `whisper.cpp`, with LM Studio, Ollama, and `stable-diffusion.cpp` as downstream `ggml-vulkan` targets. Every shader change must pass Vulkan validation (`val_errors=0`), CPU-reference checks, and same-commit end-to-end timing before its numbers count.

```text
$ vk-evolve doctor
vk-evolve doctor (linux/x86_64)

[GPU 0] AMD Radeon RX 6800 XT (RADV NAVI21) (AMD / discrete)
  Vulkan 1.4 | Driver: radv Mesa 26.2.5
  VRAM: 16384 MiB (host-visible: 16384 MiB) | UMA: no | ReBAR: yes
  Subgroup: 64 (range 32..=64) | LDS: 64 KB | FP16: yes | IntDot: yes | CoopMat: no | BF16: no | Arch: AMD_RDNA2

$ vk-evolve recommend --repo llama.cpp --checkout ../llama.cpp
```

## Measured results (AMD RX 6800 XT, Mesa RADV)

Percentages show changes in `llama.cpp` throughput (higher is better) and `whisper.cpp` runtime (lower is better).

| Target | Change | Headline result | Status & proof |
| --- | --- | --- | --- |
| `llama.cpp` Flash Attention | Wave32 scalar `Q_IN_REGS`, `exp2()`, `fma()` | **+6% to +19%** prompt (1.76x to 2.20x op); `tg128` neutral (-0.1% to +0.7%) | [Merged #34153](https://github.com/ggml-org/llama.cpp/pull/34153) · [Report](results/llama-flash-attn-rdna2.md) · [Original patch](results/llama-flash-attn-rdna2.patch) |
| `llama.cpp` quantized prefill | RDNA 2 `128x64`/`128x128` tiles, strided LDS, `split_k` | **+11.5% to +14.4%** `pp512` to `pp4096` (`efa8709`); `tg128` neutral (-0.1%) | [Open PR #36135](https://github.com/ggml-org/llama.cpp/pull/36135) · [Report](results/llama-prefill-rdna2.md) · [Patch](results/llama-prefill-rdna2.patch) |
| `llama.cpp` MoE prefill | `MUL_MAT_ID` `BK_STEP=4`, `AMD_RDNA2` `128x64` tile | **+7.84%** `pp2048` / **+9.10%** `pp512` (`OLMoE`, `d=0`); `tg128` neutral | Verified · [Report](results/llama-moe-rdna2.md) · [Patch](results/llama-moe-rdna2.patch) |
| `llama.cpp` decode (`tg128`) | `AMD_RDNA2` `DMMV_WG_SIZE_LARGE` and float-dequant cutoff | **+4.96% to +6.00%** `Q4_K_M`/`Q4_0`; **+1.80% to +1.89%** `Q8_0`; `pp512` neutral | Verified · [Report](results/llama-tg128-rdna2.md) · [Patch](results/llama-tg128-rdna2.patch) |
| `whisper.cpp` attention scale | Fold `Q`/`K` scale into `flash_attn_ext` | **-2.8% to -5.4%** decode and batched decode | [Open PR #4244](https://github.com/ggml-org/whisper.cpp/pull/4244) · [Patch](results/whisper-decoder-graph-scale.patch) |
| `whisper.cpp` `NORM_MUL_ADD` | Fuse `NORM + MUL (+ ADD)` with `subgroupAdd` | **-8.3% to -14.1%** `whisper-bench`; **-1.8% to -3.4%** `whisper-cli` | Verified · [Split](results/whisper-decoder-split.md) · [Patch](results/whisper-norm-mul-add.patch) |
| `whisper.cpp` `MUL_MAT_ADD` | Batch-N bias and residual fusion (`ne[1] <= max_cols`) | **-6.4% to -7.8%** `whisper-bench` Batchd; **-5.0% to -5.4%** CLI | Verified · [Split](results/whisper-decoder-split.md) · [Patch](results/whisper-batch-n-mul-mat-add.patch) |

All runtime gains above were measured on one RX 6800 XT. A contributor [tested five `llama.cpp` patches on an RX 9070 (RDNA 4)](results/llama-rdna4-ab.md): all five passed `FLASH_ATTN_EXT` and `MUL_MAT` CPU-reference checks, but none showed a repeatable end-to-end speedup on that card (several workloads skipped the modified paths, one `pp512@d4096` +5.6% result varied as much as the gain, and `llama-tg128-rdna2.patch` was excluded).

<details>
<summary>Patch scope notes, per-op breakdowns, and RDNA 3 A/B test kits</summary>

- `llama-prefill-rdna2.patch`: `mul_mmq.comp` indexing and `BK_STEP=2` affect all integer-dot `mul_mmq` devices; `ggml_vk_amd_large_tile_supported` applies to discrete non-GCN AMD GPUs with `integer_dot_product` and without `coopmat_support`. Historical `756aea7` op breakdown: +16.5% `Q4_K`, +30.2% `Q5_K`, 2.04x to 2.20x small-batch `n=16/32`. `Q4_0` stays on the medium `64x64` tile (+0.2%, within noise).
- `llama-moe-rdna2.patch`: `MUL_MAT_ID` `BK_STEP=4`, strided LDS indexing in `mul_mmq.comp`, and dropping dense `Q5_K`/`Q6_K` `BK_STEP` from `4` to `2` in `mul_mmq_shmem_types.glsl` touch all integer-dot `mul_mmq` GPUs (shared-memory limits still gate larger tiles in `ggml_vk_matmul_int_shmem_support`), while the `128x64` `l_warptile_mmqid_int*` tile is gated to `AMD_RDNA2`. Measured on `OLMoE-1B-7B-0125-Instruct-Q4_K_M` at locked `COMPUTE` clocks (+5.41% `pp2048` / +4.72% `pp512` at `d=4096`; `MUL_MAT_ID` op time -12.0%, `q4_K` -20.9%). Dense prefill, `auto` clocks, and other quantizations remain untested on that card. Targets stock `efa8709` and does not apply on top of `llama-prefill-rdna2.patch`.
- `llama-tg128-rdna2.patch`: gated to `AMD_RDNA2` only. Measured on `Qwen2.5-3B-Instruct` in `Q4_K_M` (+5.51% to +5.88% `COMPUTE`, +4.96% to +5.29% `auto`), `Q4_0` (+5.66% to +6.00% `auto`), and `Q8_0` (+1.80% to +1.89% `auto`) across `d=0` and `d=4096`. Applying the same float-dequant heuristic to `OLMoE-1B-7B-0125-Instruct-Q4_K_M` (`COMPUTE` clocks) improved MoE `tg128` by +1.93% (`d=0`) and +1.12% (`d=4096`).
- `whisper-norm-mul-add.patch` and `whisper-batch-n-mul-mat-add.patch`: both touch cross-vendor `ggml-vulkan` paths and were measured on RX 6800 XT at locked `COMPUTE` clocks (`base.en` and `large-v3-turbo-q5_0`, 14/14 ctest). An earlier `whisper-q50-mmvq-bypass.patch` (included in the combined `auto`-clock run in [results/whisper-decoder-results.md](results/whisper-decoder-results.md)) was dropped after isolated testing in [results/whisper-decoder-split.md](results/whisper-decoder-split.md) measured 0.0% on Decode and +3.9% slower Batchd on `large-v3-turbo-q5_0`.
- RDNA 3 `Q6_K` cooperative-matrix A/B kit ([kit](results/llama-rdna3-q6k-ab-kit.md), [baseline](results/llama-rdna3-q6k-baseline.md), [Patch A](results/llama-rdna3-q6k-loop-prefetch.patch), [Patch B](results/llama-rdna3-q6k-full-bm128.patch)): two standalone `git apply` patches against stock `llama.cpp` `efa8709` targeting `mul_mmq_cm1.comp` (`KSCALES == 2`) loop overhead and `AMD_RDNA3`-only `BM=128` tiling. Statically verified with `glslc` and `spirv-val` (0 errors across all 6 variants); no runtime speedup is claimed before an RX 7900 XTX run.
- RDNA 3 Vulkan `bf16` `MUL_MAT` audit ([report](results/llama-rdna3-bf16-audit.md)): analysis of a third-party RX 7900 XTX (Mesa RADV 25.2.8) dataset from `ggml-org/llama.cpp#34180`, where Vulkan `bf16` `MUL_MAT` ran 4.6x to 5.8x slower than ROCm WMMA and accounted for 49.4% to 52.8% of logged `MUL_MAT` time in `Q6_K` and `Q8_0` models.

</details>

## Quickstart

### Install

Download a Linux or Windows archive from [GitHub Releases](https://github.com/AccursedGalaxy/vk-evolve/releases), extract it, and add the directory to your `PATH`. Or build from source with Rust 1.88+:

```bash
cargo build --release --locked
./target/release/vk-evolve --version
```

On Windows, run `.\target\release\vk-evolve.exe`.

### Core commands

```bash
# 1. Inspect VRAM, ReBAR/BAR1 limits, subgroups, CoopMat, BF16, and software fallbacks
vk-evolve doctor

# 2. Match your GPU against patches/manifest.json (checks a Git tree without modifying it)
vk-evolve recommend --repo llama.cpp --checkout ../llama.cpp --json

# 3. Run the standard Qwen2.5-3B Vulkan benchmark (or back-to-back A/B via --compare)
vk-evolve bench
vk-evolve bench --llama-bench ./stock/llama-bench --compare ./patched/llama-bench --model ./qwen2.5-3b-instruct-q4_k_m.gguf

# 4. Profile a live command with GGML_VK_PERF_LOGGER=1 or parse a saved log
vk-evolve profile --log runs/perf_bench_turbo_final.log --gpu 0
```

You can also benchmark without installing `vk-evolve` using an official [`ggml-org/llama.cpp` Vulkan release](https://github.com/ggml-org/llama.cpp/releases):

```bash
llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 -o json > bench.json
```

<details>
<summary>Checkout matching, offline mode, experimental 2a9fb59 ports, and shader eval / sweep</summary>

- `recommend --checkout <path>` runs read-only Git apply checks against your working tree, returning `applicable_patches` and `skipped_patches`. Add `--profile-log <log>` to rank patches by measured slow ops from a `GGML_VK_PERF_LOGGER=1` run. Without `--checkout`, the list contains unchecked GPU matches. For offline analysis, save `vk-evolve doctor --json > doctor.json` on the target machine and pass `--doctor-json doctor.json`.
- Experimental `2a9fb59` ports: the [seven ports for `llama.cpp` `2a9fb59`](patches/llama.cpp/2a9fb59) are experimental. On that revision, the [RX 6800 XT prefill test](results/llama-2a9fb59-ports.md) measured 10.2% to 14.0% higher prompt throughput on Qwen2.5-3B `Q4_K_M`, with no decode gain. Always test patches in a separate copy and compare against your installed build.
- Live profiling on multi-GPU systems: `vk-evolve profile --export` respects `GGML_VK_VISIBLE_DEVICES` and prefers discrete hardware GPUs by default, or you can pass `--gpu <index>` from `vk-evolve doctor`.
- Shader `eval` and `sweep` (Linux only): requires `bash`, `g++`, `glslc`, Vulkan development headers, `VK_LAYER_KHRONOS_validation`, and a local `whisper.cpp` checkout at `build/whisper.cpp` for shader includes:

```bash
git clone https://github.com/ggml-org/whisper.cpp build/whisper.cpp
vk-evolve eval path/to/flash_attn.comp
vk-evolve sweep --shape llama128 --cooldown 2
```

</details>

## Use with a coding agent

Install the skill for Claude Code, Codex, OpenCode, or Antigravity:

```bash
npx skills add AccursedGalaxy/vk-evolve
```

`vk-evolve` outputs structured Vulkan hardware facts, patch matches from [`patches/manifest.json`](patches/manifest.json), and A/B benchmark diffs while your agent handles OS setup and local builds.

<details>
<summary>Or paste this prompt directly into any coding agent</summary>

```text
Use vk-evolve (https://github.com/AccursedGalaxy/vk-evolve) to diagnose slow Vulkan inference. Check the CLI version, profile my workload and run recommend with --repo and --checkout on my source tree. Keep my installed build as a control. Test compatible patches in a separate copy with Vulkan validation and same-commit benchmarks. Leave my checkout and power settings alone.
```

</details>

## Voxtype dictation

This experimental benchmark targets VoxASR, which has its own Vulkan
backend. On Linux with AMD GPU memory counters, compare the installed
Voxtype with a local build on the same recording. Run from the project
or release root with the desktop daemon idle.

```sh
vk-evolve voxtype --candidate /path/to/voxtype recording.wav
```

The [replay benchmark](benchmarks/voxtype.md) checks exact text and reports
transcription time, model load and peak VRAM. It keeps audio and transcripts
local. The [desktop test](benchmarks/voxtype.md#measure-desktop-delivery)
also checks the last character and idle VRAM.

On one RX 6800 XT, median transcription time was 240 ms lower in both
clip groups with the patched local build than with packaged Voxtype 1.4.4.
Peak resident VRAM was 189 MiB lower. All 11 transcripts matched. Build flags differed,
so these [results](results/voxtype-dictation.md) cannot isolate the effect
of the VoxASR patch. The desktop timings combine recognition, modified
`wtype` and a 15 ms delay before typing.

## Guides & community leaderboard

**Testing a patch?** [Report a patch result](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=patch-feedback.yml) even if it runs slower or fails a check. Stock `llama.cpp` tools are enough. Maintainers can [compare saved runs offline](CONTRIBUTING.md#review-a-submission-offline) with a source build.

Across the four GPUs on the [community leaderboard](results/leaderboard/README.md#throughput-with-4096-tokens-in-context), filling 4,096 tokens of context cut `pp2048` throughput by 18.9% to 60.2% and generation throughput by 5.0% to 18.8%. Matrix multiplication took the largest share of GPU time in every full profile; during [generation on the Arc B580](docs/gpus/intel-arc-and-apus.md#arc-b580-on-windows), one `Q4_K` matrix-vector shape accounted for 34.7% of logged GPU time.

If you have an AMD RX 6000, RX 7000, or RX 9000 GPU, Intel Arc, Steam Deck, ROG Ally, or Strix Halo, run stock `llama-bench` (or `vk-evolve bench`) and submit your JSON through the [Benchmark Submission form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml) or a PR in [`results/leaderboard/`](results/leaderboard/README.md).

- [Troubleshooting slow Vulkan](https://accursedgalaxy.github.io/vk-evolve/docs/troubleshooting-slow-vulkan.html): BAR1/ReBAR limits, software fallbacks, Linux `amdgpu` clock traps, Arc A770 4K context drops, and RDNA 3 `bf16` gaps.
- [ggml-vulkan profiling handbook](https://accursedgalaxy.github.io/vk-evolve/docs/ggml-vulkan-profiling.html): `GGML_VK_PERF_LOGGER=1`, op-to-shader mapping, `RADV_DEBUG=shaderstats`, and safe validation.
- GPU guides: [AMD RDNA 2](https://accursedgalaxy.github.io/vk-evolve/docs/gpus/amd-rdna2.html), [AMD RDNA 3](https://accursedgalaxy.github.io/vk-evolve/docs/gpus/amd-rdna3.html), [Intel Arc and AMD APUs](https://accursedgalaxy.github.io/vk-evolve/docs/gpus/intel-arc-and-apus.html).
- Agent index and skill: [`llms.txt`](llms.txt) and [`skills/vk-evolve/SKILL.md`](skills/vk-evolve/SKILL.md).

## Repository layout & verification rules

- `src/`: Rust CLI (`doctor`, `recommend`, `bench`, `voxtype`, `compare`, `profile`, `eval`, `sweep`, `leaderboard`).
- `patches/`: Embedded ggml-vulkan registry (`patches/manifest.json`) and separate experimental Voxtype patches.
- `docs/` and `skills/`: Profiling handbook, GPU guides, GitHub Pages site, and coding-agent skill.
- `harnesses/` and `benchmarks/`: C++ shader micro-benchmarks and guarded GPU runner (`safe_gpu_run.sh`).
- `results/` and `notes/`: Upstream patches, benchmark reports, community leaderboard, and hardware notes.

Shader timings require `validation=on`, `val_errors=0`, `non_finite=0`, and a passing CPU-reference check. Micro-benchmark gains are confirmed end-to-end in `whisper.cpp` or `llama.cpp` before being reported. Sweeps and `test-backend-ops` runs use narrow shape filters and cooldown pacing to avoid GPU power spikes.
