# vk-evolve

Vulkan diagnostics, bottleneck profiling, and shader tuning for `ggml-vulkan` (`whisper.cpp` and `llama.cpp`) on consumer GPUs.

About 27% of PC GPUs are AMD Radeon or Intel Arc, alongside handhelds like the Steam Deck and ROG Ally and unified-memory APUs. On those systems, Vulkan is often the most practical backend for local inference, and the default shaders are frequently under-tuned.

## Measured results (AMD RX 6800 XT / RDNA 2, Mesa RADV)

All measurements below are from a single GPU (AMD Radeon RX 6800 XT on Mesa RADV). Results on other GPUs are not yet measured.

| Target | Optimization | Measured result | Status / proof |
| --- | --- | --- | --- |
| `llama.cpp` Flash Attention (`f16` / `q8_0`) | Wave32 scalar `Q_IN_REGS`, `exp2()`, and `fma()` | 1.76x to 2.20x `FLASH_ATTN_EXT` prefill op; +6% to +19% end-to-end prompt processing (+18% to +19% at `pp8192`); `tg128` roughly unchanged (+0.7% to -0.1%) | Open PR [`ggml-org/llama.cpp#34153`](https://github.com/ggml-org/llama.cpp/pull/34153) · [Report](results/llama-flash-attn-rdna2.md) |
| `llama.cpp` quantized prefill (`mul_mmq`) | `128x64`/`128x128` RDNA 2 tiles, bank-conflict-free LDS indexing, `Q5_K`/`Q6_K` `BK_STEP=2`, `split_k` | +14.6% `pp512`, +16.5% `Q4_K`, +30.2% `Q5_K`, 2.04x to 2.20x small-batch `n=16/32`; `Q4_0` unchanged (+0.2%, within noise) | Verified (1,597/1,597 CPU-ref, 0 val errors) · [Report](results/llama-prefill-rdna2.md) · [Patch](results/llama-prefill-rdna2.patch) |
| `whisper.cpp` decoder self-attention | Fold `Q`/`K` scale into `flash_attn_ext` (scale fold only) | About -2.8% to -5.4% on decode and batched decode | Open PR [`ggml-org/whisper.cpp#4244`](https://github.com/ggml-org/whisper.cpp/pull/4244) · [Patch](results/whisper-decoder-graph-scale.patch) |
| `whisper.cpp` full decoder (`base.en` and `large-v3-turbo-q5_0`) | Four changes combined: fused `NORM_MUL_ADD`, Batch-N `MUL_MAT_ADD`, FA scale fold, and dropped `Q5_0` MMVQ bypass | 1.23x to 1.39x end-to-end (1.52x Batchd, incl. dropped `Q5_0` bypass) | Verified (0 val errors, 14/14 ctest) · [Report](results/whisper-decoder-results.md) · [Split](results/whisper-decoder-split.md) |

The `llama.cpp` Flash Attention speedup is on prompt processing; token generation (`tg128`) is roughly unchanged (+0.7% on `f16` KV and -0.1% on `q8_0` KV). The `llama.cpp` quantized prefill gains vary by quantization type (`Q4_0` stays on the medium tile and is unchanged at +0.2%, within noise). Note that the `mul_mmq.comp` indexing and `BK_STEP=2` changes affect all devices running integer-dot `mul_mmq`, while only the RX 6800 XT on Mesa RADV has been measured so far (see the scope section in [Report](results/llama-prefill-rdna2.md)). For `whisper.cpp`, the 1.23x to 1.39x full-decoder gain comes from all four changes combined (measured under default `auto` clocks and including the `Q5_0` MMVQ bypass), while upstream `whisper.cpp#4244` is only the Q/K scale fold (about -2.8% to -5.4% on decode and batched decode). Follow-up isolated locked-clock testing in [results/whisper-decoder-split.md](results/whisper-decoder-split.md) found that the `Q5_0` MMVQ bypass is neutral on `Decode` and +3.9% slower on `Batchd`, so that change is being dropped while `NORM_MUL_ADD` and Batch-N `MUL_MAT_ADD` are kept.

## Quickstart

Download a prebuilt Linux or Windows binary from [GitHub Releases](https://github.com/AccursedGalaxy/vk-evolve/releases), or build from source with Rust 1.88+ (no Vulkan SDK or Python needed for `doctor`, `bench`, `profile`, and `leaderboard`):

```bash
cargo build --release --locked
```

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
```

### 2. Check your GPU (`doctor`)

Reads your installed Vulkan driver (`libvulkan.so.1` or `vulkan-1.dll`) directly to report VRAM, ReBAR and 256 MiB BAR1 limits, subgroup sizes, `VK_KHR_cooperative_matrix`, and software-renderer fallbacks:

```bash
vk-evolve doctor
```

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

If you have an AMD RX 6000, RX 7000, or RX 9000 GPU, Steam Deck, ROG Ally, Strix Halo, or Intel Arc GPU, run stock `llama-bench` (or `vk-evolve bench`) and submit the JSON through the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml) or a PR in [`results/leaderboard/`](results/leaderboard/README.md).

## Repository layout

- `src/`: Rust CLI (`doctor`, `bench`, `profile`, `eval`, `sweep`, `leaderboard`).
- `harnesses/`: C++ Vulkan micro-benchmarks that compile, validate, verify against CPU reference, and time individual shaders.
- `benchmarks/`: baseline scripts and the guarded GPU runner (`safe_gpu_run.sh`).
- `results/`: upstream patches, benchmark reports, and community entries under `leaderboard/`.
- `notes/`: hardware baselines and RDNA 2 / Vulkan notes.

## Rules for every run

No timing counts without `validation=on`, `val_errors=0`, `non_finite=0`, and a passing CPU-reference check. Micro-benchmark gains are confirmed end-to-end in `whisper.cpp` or `llama.cpp` before being reported. Sweeps and `test-backend-ops` runs use narrow shape filters and cooldown pacing to avoid GPU power spikes.
