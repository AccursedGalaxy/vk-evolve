# vk-evolve

Vulkan diagnostics, bottleneck profiling, and shader tuning for `ggml-vulkan` (`whisper.cpp` and `llama.cpp`) on consumer GPUs.

About 27% of PC GPUs are AMD Radeon or Intel Arc, alongside handhelds like the Steam Deck and ROG Ally and unified-memory APUs. On those systems, Vulkan is often the most practical backend for local inference, and the default shaders are frequently under-tuned.

## Proven results (AMD RX 6800 XT / RDNA 2, Mesa RADV)

| Target | Optimization | Speedup | Status / proof |
| --- | --- | --- | --- |
| `llama.cpp` Flash Attention (`f16` / `q8_0`) | Wave32 scalar `Q_IN_REGS`, `exp2()`, and `fma()` | 1.76x to 2.20x op / +18 to 19% `pp8192` | Upstream [`ggml-org/llama.cpp#34153`](https://github.com/ggml-org/llama.cpp/pull/34153) · [Report](results/llama-flash-attn-rdna2.md) |
| `llama.cpp` quantized prefill (`mul_mmq`) | `128x64`/`128x128` RDNA 2 tiles, bank-conflict-free LDS indexing, `Q5_K`/`Q6_K` `BK_STEP=2`, `split_k` | +14.4% `pp512`, +16.5% `Q4_K`, +30.2% `Q5_K`, 2.04x to 2.20x small-batch `n=16/32` | Verified (1,516/1,516 CPU-ref, 0 val errors) · [Report](results/llama-prefill-rdna2.md) · [Patch](results/llama-prefill-rdna2.patch) |
| `whisper.cpp` decoder self-attention | Fold `Q`/`K` scale into `flash_attn_ext` | -3.8% to -5.4% Decode | Upstream [`ggml-org/whisper.cpp#4244`](https://github.com/ggml-org/whisper.cpp/pull/4244) · [Patch](results/whisper-decoder-graph-scale.patch) |
| `whisper.cpp` full decoder (`base.en` and `large-v3-turbo-q5_0`) | Fused `NORM_MUL_ADD`, Batch-N `MUL_MAT_ADD`, `Q5_0` MMVQ bypass, and FA scale fold | 1.23x to 1.39x end-to-end (1.52x Batchd) | Verified (0 val errors, 14/14 ctest) · [Report](results/whisper-decoder-results.md) |

## Quickstart

Download a prebuilt Linux or Windows binary from [GitHub Releases](https://github.com/AccursedGalaxy/vk-evolve/releases), or build from source with Rust 1.88+ (no Vulkan SDK or Python needed for `doctor`, `profile`, and `leaderboard`):

```bash
cargo build --release --locked
```

### 1. Check your GPU (`doctor`)

Reads your installed Vulkan driver (`libvulkan.so.1` or `vulkan-1.dll`) directly to report VRAM, ReBAR and 256 MiB BAR1 limits, subgroup sizes, `VK_KHR_cooperative_matrix`, and software-renderer fallbacks:

```bash
vk-evolve doctor
```

### 2. Find bottlenecks (`profile`)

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

### 3. Verify and tune shaders (`eval` / `sweep`)

Each shader candidate has to compile to SPIR-V, pass Vulkan validation (`val_errors=0`) with zero NaN or Inf values, and match the FP64 CPU reference before its timing counts.

`eval` and `sweep` currently target Linux with `bash`, `g++`, `glslc`, and a local `whisper.cpp` checkout at `build/whisper.cpp` (used for the `ggml-vulkan` shader include headers):

```bash
# One-time setup for shader includes
git clone https://github.com/ggml-org/whisper.cpp build/whisper.cpp

# Evaluate a candidate flash_attn.comp
vk-evolve eval path/to/flash_attn.comp

# Sweep Wave32/Wave64 and tile configs with cooldown pacing
vk-evolve sweep --shape llama128 --cooldown 2
```

## Community GPU leaderboard

If you have an AMD RX 6600/7800/9070, Steam Deck, Strix Halo, or Intel Arc, run `vk-evolve profile --export` and open a one-file PR in [`results/leaderboard/`](results/leaderboard/README.md).

## Repository layout

- `src/`: Rust CLI (`doctor`, `profile`, `eval`, `sweep`, `leaderboard`).
- `harnesses/`: C++ Vulkan micro-benchmarks that compile, validate, verify against CPU reference, and time individual shaders.
- `benchmarks/`: baseline scripts and the guarded GPU runner (`safe_gpu_run.sh`).
- `results/`: upstream patches, benchmark reports, and community entries under `leaderboard/`.
- `notes/`: hardware baselines and RDNA 2 / Vulkan notes.

## Rules for every run

No timing counts without `validation=on`, `val_errors=0`, `non_finite=0`, and a passing CPU-reference check. Micro-benchmark gains are confirmed end-to-end in `whisper.cpp` or `llama.cpp` before being reported. Sweeps and `test-backend-ops` runs use narrow shape filters and cooldown pacing to avoid GPU power spikes.
