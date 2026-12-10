---
title: "ggml-vulkan profiling, GPU guides & patches"
description: "Vulkan diagnostics, GGML_VK_PERF_LOGGER profiling guides, and hardware-verified compute shader patches for llama.cpp and whisper.cpp on AMD Radeon, Intel Arc, and handheld GPUs."
---

<div class="hero">
  <span class="hero-tag">ggml-vulkan · llama.cpp · whisper.cpp</span>
  <h1>Faster local AI on AMD, Intel Arc, and handheld GPUs</h1>
  <p>Vulkan diagnostics, per-op <code>GGML_VK_PERF_LOGGER=1</code> profiling guides, and validation-clean compute shader patches for consumer non-NVIDIA GPUs.</p>
  <div class="hero-actions">
    <a class="btn btn-primary" href="./ggml-vulkan-profiling.md">Profiling handbook</a>
    <a class="btn" href="../results/leaderboard/README.md">GPU leaderboard</a>
    <a class="btn" href="../llms.txt">llms.txt</a>
    <a class="btn" href="https://github.com/AccursedGalaxy/vk-evolve/releases">Download v0.2.0</a>
  </div>
</div>

## Guides by hardware and workflow

<div class="card-grid">
  <a class="card" href="./ggml-vulkan-profiling.md">
    <span class="card-title">Profiling handbook</span>
    <span class="card-desc">Run <code>GGML_VK_PERF_LOGGER=1</code>, map slow ops to <code>vulkan-shaders/*.comp</code>, check <code>RADV_DEBUG=shaderstats</code>, and validate with <code>spirv-val</code>.</span>
  </a>
  <a class="card" href="./gpus/amd-rdna2.md">
    <span class="card-title">AMD RDNA 2</span>
    <span class="card-desc">RX 6600 to 6900 XT and Steam Deck. Verified Flash Attention, quantized prefill, MoE <code>MUL_MAT_ID</code>, <code>tg128</code> decode, and <code>whisper.cpp</code> patches.</span>
  </a>
  <a class="card" href="./gpus/amd-rdna3.md">
    <span class="card-title">AMD RDNA 3</span>
    <span class="card-desc">RX 7600 to 7900 XTX. <code>bf16</code> 4.6x to 5.8x Vulkan vs. ROCm WMMA audit and <code>Q6_K</code> cooperative-matrix A/B test kit.</span>
  </a>
  <a class="card" href="./gpus/intel-arc-and-apus.md">
    <span class="card-title">Intel Arc &amp; AMD APUs</span>
    <span class="card-desc">Arc A770 / B580 and Radeon 780M / 890M / Strix Halo. ReBAR / BAR1 diagnostics and stock benchmark submission commands.</span>
  </a>
</div>

## Measured RX 6800 XT results (Mesa RADV)

All measurements below are from a single AMD Radeon RX 6800 XT (`gfx1030`, Mesa RADV). Every patch passed `VK_LAYER_KHRONOS_validation` with 0 validation errors and CPU-reference checks.

| Target | Optimization | Measured result | Patch &amp; report |
| --- | --- | --- | --- |
| `llama.cpp` Flash Attention (`f16` / `q8_0` KV) | Wave32 scalar `Q_IN_REGS`, `exp2()`, `fma()` | +6% to +19% prompt processing (+18% to +19% at `pp8192`); `tg128` neutral | [Report](../results/llama-flash-attn-rdna2.md) · [Patch](../results/llama-flash-attn-rdna2.patch) |
| `llama.cpp` quantized prefill (`mul_mmq`) | `128x64`/`128x128` tiles, strided LDS, `Q5_K`/`Q6_K` `BK_STEP=2`, `split_k` | +14.4% `pp512`, +12.7% `pp2048`, +11.5% `pp4096`; `tg128` neutral | [Report](../results/llama-prefill-rdna2.md) · [Patch](../results/llama-prefill-rdna2.patch) |
| `llama.cpp` MoE prefill (`MUL_MAT_ID`) | `BK_STEP=4`, strided LDS, `AMD_RDNA2` `128x64` `mmqid` tile | `OLMoE` (`COMPUTE` clocks): +7.84% `pp2048` (`d=0`), +5.41% (`d=4096`) | [Report](../results/llama-moe-rdna2.md) · [Patch](../results/llama-moe-rdna2.patch) |
| `llama.cpp` token generation (`tg128`) | `AMD_RDNA2`-only `DMMV_WG_SIZE_LARGE` + float-dequant cutoff | `Q4_K_M`: +5.51% to +5.88% (`COMPUTE`), +4.96% to +5.29% (`auto`); `Q4_0`: +5.66% to +6.00% (`auto`); `Q8_0`: +1.80% to +1.89% (`auto`) | [Report](../results/llama-tg128-rdna2.md) · [Patch](../results/llama-tg128-rdna2.patch) |
| `whisper.cpp` fused `NORM_MUL_ADD` | Fuse `NORM + MUL (+ ADD)` with 1D broadcast bias (plus `scale fold` `#4244` and `Batch-N` in split report) | `NORM_MUL_ADD` (`COMPUTE`): `whisper-bench` Total -14.1% (`base.en`) / -8.3% (`large-v3-turbo-q5_0`); `whisper-cli` end-to-end Total -3.4% / -1.8% | [Split report](../results/whisper-decoder-split.md) · [Patch](../results/whisper-norm-mul-add.patch) |

Earlier baseline and micro-benchmark logs: [Phase 0 stock `whisper.cpp` baseline](../results/phase0-whisper-baseline.md) and [Phase 2 `flash_attn.comp` micro-benchmark](../results/phase2-flash-attn-results.md).

## Zero-CLI GPU benchmark

Run stock `llama-bench` on any AMD, Intel Arc, or handheld GPU and submit the JSON to add your card to the [GPU leaderboard](../results/leaderboard/README.md):

```bash
llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 -o json > bench.json
```

For AI coding agents and automation, start with [llms.txt](../llms.txt) or install the reusable skill from [`skills/vk-evolve/SKILL.md`](https://github.com/AccursedGalaxy/vk-evolve/blob/main/skills/vk-evolve/SKILL.md).
