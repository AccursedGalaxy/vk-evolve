---
title: "Troubleshooting slow llama.cpp Vulkan on AMD and Intel Arc"
description: "Fix slow ggml-vulkan inference in llama.cpp and whisper.cpp on AMD Radeon, Intel Arc, and handheld GPUs: BAR1/ReBAR limits, software fallbacks, amdgpu clocks, RDNA 3 bf16, Arc A770 Flash Attention, and GGML_VK_PERF_LOGGER=1."
target_repo: "ggml-org/llama.cpp"
backend: "ggml-vulkan"
gpus: ["AMD RX 6800 XT", "AMD RX 7900 XTX", "AMD RX 9070", "Intel Arc A770", "Intel Arc B580", "AMD Radeon 780M", "AMD Radeon 890M", "AMD Strix Halo", "Steam Deck"]
ops: ["FLASH_ATTN_EXT", "MUL_MAT", "MUL_MAT_VEC", "MUL_MAT_ID"]
---

# Troubleshooting slow `llama.cpp` Vulkan on AMD and Intel Arc

When `llama.cpp` or `whisper.cpp` runs slowly on Vulkan (`ggml-vulkan`), the bottleneck is usually one of five concrete issues: a wrong device or software fallback, a 256 MiB BAR1 window, low Linux memory clocks, a missing cooperative-matrix path, or a slow shader for a specific quantization or context depth.

Every check below works with stock `llama.cpp` binaries or with the optional `vk-evolve` CLI (`doctor`, `profile`, `recommend`, `bench`).

## 1. Check the active Vulkan device and capabilities first

Before changing flags or shaders, verify that `ggml-vulkan` is using your hardware GPU and check its extensions:

```bash
vk-evolve doctor
```

Without `vk-evolve`, run `vulkaninfo --summary` and check the `ggml_vulkan:` startup lines printed by `llama-bench` or `llama-server`.

| Symptom in logs or `doctor` | Cause | What to try |
| --- | --- | --- |
| `llvmpipe`, `lavapipe`, `swiftshader`, or Microsoft `Dozen` | Software Vulkan fallback or wrong ICD | Install the native vendor Vulkan ICD (Mesa RADV, Mesa ANV, AMD/Intel Windows driver) or select the hardware GPU with `GGML_VK_VISIBLE_DEVICES=0` (or the index from `vk-evolve doctor`). |
| `bar1_trap: true` or 256 MiB host-visible VRAM on a discrete GPU | Resizable BAR / Above 4G Decoding disabled in BIOS | Enable Above 4G Decoding and ReBAR in BIOS, or test `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`. |
| `matrix cores: none` on Intel Arc A770 (Windows) | Stock `ggml-vulkan` disables cooperative matrices on Windows Xe1 discrete GPUs | Expect scalar Flash Attention at long context; see the Arc A770 section below. |
| `bf16: 0` on AMD RDNA 3 (Mesa RADV) | RADV disables `VK_KHR_shader_bfloat16` by default on GFX11 | On Mesa 26.1+, test `RADV_EXPERIMENTAL=bfloat16` if hardware BF16 precision fits your workload. |

## 2. Linux AMD `amdgpu` clock trap (`pp_dpm_mclk` and `COMPUTE` vs. `auto`)

On Linux with `amdgpu`, the default `BOOTUP_DEFAULT` (`auto`) power profile can leave VRAM clocks at lower DPM states (such as `456 MHz` instead of `1000 MHz` on an RX 6800 XT) during short `tg128` decode bursts, or ramp more slowly than locked `COMPUTE` mode. That can skew stock vs. patched results if the active clock state changes between runs.

Check your active memory clock state and power profile while `llama-bench` runs:

```bash
cat /sys/class/drm/card*/device/pp_dpm_mclk
cat /sys/class/drm/card*/device/pp_power_profile_mode
```

Look for the `*` marker in `pp_dpm_mclk`. Always compare two builds or flag settings under the same power profile, and verify decode changes under both `COMPUTE` and default `auto` at `d=0` and `d=4096`. See the [AMD RDNA 2 guide](gpus/amd-rdna2.md) for details.

## 3. Intel Arc A770 long-context slowdown (`d=4096`)

In the [community leaderboard](../results/leaderboard/README.md#throughput-with-4096-tokens-in-context), a Windows Intel Arc A770 (driver 32.0.101.9034) dropped from **2,376.15 to 807.40 tokens/s (-66.0%)** on `pp512` when 4,096 tokens were already in context, and `pp2048` dropped **60.2%**.

A separate `GGML_VK_PERF_LOGGER=1` trace showed `FLASH_ATTN_EXT` taking **471.25 of 658.75 ms (71.5%)** in the measured `pp512` block at depth 4,096 because Windows Xe1 discrete GPUs fall back to the scalar Flash Attention path.

What you can test on a Windows A770:
- Compare `-fa 0` against `-fa 1` at your target context depth. On the tested `Qwen2.5-3B-Instruct Q4_K_M` workload at `d=4096`, stock `-fa 0` reached about 1,400 tokens/s on `pp2048` vs. about 695 tokens/s for stock `-fa 1`.
- Review the [masked scalar Flash Attention K/V staging report](../results/llama-flash-attn-a770.md) (+33.7% to +35.5% on `pp2048` at `d=4096` with `-fa 1` enabled).

For Intel Arc B580 decode timings and `MUL_MAT_VEC` findings, see the [Intel Arc and AMD APUs guide](gpus/intel-arc-and-apus.md).

## 4. AMD RDNA 3 `bf16` and `Q6_K` prompt-processing gaps

On AMD RX 7900 XTX (RDNA 3, Mesa RADV), Vulkan often matches or beats ROCm on single-token decode (`tg128`), yet prompt processing can trail ROCm WMMA sharply on `bf16` or `Q6_K` weights:

- **Operator-level `bf16` `MUL_MAT` (4.6x to 5.8x gap vs. ROCm WMMA):** In a third-party RX 7900 XTX profile from `ggml-org/llama.cpp#34180`, `bf16` `MUL_MAT` operator throughput ran 4.6x to 5.8x slower than ROCm WMMA (rocBLAS) and accounted for 49.4% to 52.8% of logged Vulkan `MUL_MAT` time in `Q6_K` and `Q8_0` models (not an end-to-end `pp` figure). On Mesa 26.1+, test `RADV_EXPERIMENTAL=bfloat16` and check for `bf16: 1` in `ggml_vulkan` startup output. On Mesa 25.x or non-coopmat GPUs, see the [scalar `bf16` report](../results/llama-bf16-scalar.md). Full breakdown: [RDNA 3 `bf16` audit](../results/llama-rdna3-bf16-audit.md).
- **`Q6_K` cooperative matrix:** Two statically verified patches for `mul_mmq_cm1.comp` await RX 7900 XTX timing in the [RDNA 3 `Q6_K` A/B test kit](../results/llama-rdna3-q6k-ab-kit.md).

## 5. AMD RDNA 2 non-coopmat prefill and decode

RDNA 2 GPUs (`gfx1030` to `gfx1036`, including RX 6600 to 6900 XT and Steam Deck) lack `VK_KHR_cooperative_matrix`.

- **Flash Attention:** The Wave32 scalar Flash Attention optimization merged upstream in [`llama.cpp` #34153](https://github.com/ggml-org/llama.cpp/pull/34153) (`50e24fd`). The original patch measured +6% to +19% prompt throughput on RX 6800 XT against `de96f03`. Update `llama.cpp` first if you are on an older build.
- **Quantized prefill (`mul_mmq`), MoE (`MUL_MAT_ID`), and decode (`tg128`):** Measured RX 6800 XT patches and reproduction commands are documented in the [AMD RDNA 2 guide](gpus/amd-rdna2.md).

## 6. Pinpoint your exact bottleneck with `GGML_VK_PERF_LOGGER=1`

If none of the issues above matches your GPU, capture per-op GPU timings on your real model and context depth:

```bash
GGML_VK_PERF_LOGGER=1 llama-bench \
  -m qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 1 --delay 1 \
  2>&1 | tee vk-perf.log
```

Then summarize the log and match your GPU against the patch registry (`vk-evolve` 0.3.0+):

```bash
vk-evolve profile --log vk-perf.log
vk-evolve recommend --repo llama.cpp --checkout ../llama.cpp --profile-log vk-perf.log
```

To let a coding agent (Claude Code, Codex, OpenCode, or Antigravity) run this diagnostic workflow automatically, install the skill:

```bash
npx skills add AccursedGalaxy/vk-evolve
```

For op-to-shader mapping, `RADV_DEBUG=shaderstats`, and safe validation steps, read the [ggml-vulkan profiling handbook](ggml-vulkan-profiling.md).
