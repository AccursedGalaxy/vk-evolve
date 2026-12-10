---
name: vk-evolve
description: |
  Diagnose, profile, and optimize ggml-vulkan compute performance in llama.cpp and whisper.cpp on consumer AMD Radeon (RDNA 2, RDNA 3, RX 6800 XT, RX 7900 XTX, Radeon 780M, 890M, Strix Halo, Steam Deck) and Intel Arc (A770, B580) GPUs.
  Use when users ask to speed up llama.cpp or whisper.cpp on Vulkan, debug slow prompt processing or tg128 decode, interpret GGML_VK_PERF_LOGGER=1 output, check Linux amdgpu pp_dpm_mclk and COMPUTE vs auto power profiles, inspect RADV_DEBUG=shaderstats, or validate ggml-vulkan shaders (flash_attn.comp, flash_attn_cm1.comp, mul_mmq.comp, mul_mat_vec_q) with glslc, spirv-val, and VK_LAYER_KHRONOS_validation.
license: MIT
---

# `vk-evolve`: `ggml-vulkan` profiling and optimization workflow

Use this workflow when optimizing `llama.cpp` or `whisper.cpp` on Vulkan for consumer AMD, Intel, or handheld GPUs. Prefer stock `llama.cpp` / `whisper.cpp` commands when the user does not have `vk-evolve` installed.

## 1. Check hardware, driver, and power profiles first

Before touching flags or shaders, rule out driver and clock issues:

- Inspect Vulkan devices, ReBAR / 256 MiB BAR1 limits, subgroup sizes, `VK_KHR_cooperative_matrix`, and software fallbacks (`llvmpipe` / `lavapipe`):
  ```bash
  vk-evolve doctor
  ```
  (Or check `vulkaninfo --summary` if `vk-evolve` is not installed.)
- On AMD Linux (`amdgpu`), check your active memory clock state and power profile (`BOOTUP_DEFAULT` / `auto` vs. locked `COMPUTE`) so DPM ramp behavior does not skew short `tg128` runs:
  ```bash
  cat /sys/class/drm/card*/device/pp_dpm_mclk
  cat /sys/class/drm/card*/device/pp_power_profile_mode
  ```
  Always compare stock vs. patched on the same power profile, and verify decode gains under both `COMPUTE` and `auto` profiles at `d=0` and `d=4096`.

## 2. Profile per-op bottlenecks with `GGML_VK_PERF_LOGGER=1`

Capture per-dispatch GPU timings on the real target model:

```bash
GGML_VK_PERF_LOGGER=1 llama-bench \
  -m <model>.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 \
  2>&1 | tee vk-perf.log
```

Summarize the log with `vk-evolve profile --log vk-perf.log` (or rank op families directly from the log). Map the top op to its `ggml-vulkan` shader:

- `FLASH_ATTN_EXT`: `flash_attn.comp` (scalar / RDNA 2), `flash_attn_cm1.comp` (coopmat1 / RDNA 3 / Arc), `flash_attn_cm2.comp`
- `MUL_MAT` (`n > 1`, prefill): `mul_mmq.comp` (integer-dot), `mul_mmq_cm1.comp` (coopmat1), `mul_mm.comp` (float / `bf16`)
- `MUL_MAT` (`n == 1`, decode): `mul_mat_vec_q.comp` (MMVQ), `mul_mat_vec.comp` (float dequant)
- `MUL_MAT_ID` (MoE): `mul_mmq.comp` (`MUL_MAT_ID`), `mul_mat_vec_q.comp`
- `NORM`, `MUL`, `ADD` (`whisper.cpp` decoder): `norm.comp`, `mul.comp`, `add.comp`

On Mesa RADV, check register spills with `RADV_DEBUG=shaderstats`.

## 3. Check existing verified patches before writing new code

Consult `https://raw.githubusercontent.com/AccursedGalaxy/vk-evolve/main/llms.txt` for current hardware guides and raw `git apply` patches:

- AMD RDNA 2 (`docs/gpus/amd-rdna2.md`): verified `llama.cpp` patches for scalar Flash Attention, quantized prefill (`mul_mmq`), MoE prefill (`MUL_MAT_ID`), and `tg128` decode, plus `whisper.cpp` decoder patches.
- AMD RDNA 3 (`docs/gpus/amd-rdna3.md`): `bf16` 4.6x to 5.8x slowdown audit and `Q6_K` `mul_mmq_cm1.comp` A/B test kit (statically verified, awaiting hardware timing).
- Intel Arc and AMD APUs (`docs/gpus/intel-arc-and-apus.md`): ReBAR checks and stock benchmark submission commands.

## 4. Validate every shader or dispatch change

Never report a speedup without correctness proof:

1. Compile and check SPIR-V statically with `glslc` and `spirv-val` (0 errors across all affected shader variants).
2. Run targeted `test-backend-ops test` with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` (`val_errors=0`, `non_finite=0`, CPU-reference pass). Use narrow `-o <OP>` and `-p '<regex>'` filters; avoid `test-backend-ops perf` or `grad` on GPUs prone to transient power-spike shutdowns.
3. Measure stock vs. patched back-to-back on the same commit SHA, model file, and clock profile (`llama-bench --delay 1` or `vk-evolve bench --compare ./patched/llama-bench`).
4. Keep operator-level speedups separate from end-to-end throughput gains, and state single-GPU limits and regressions plainly.
