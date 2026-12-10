---
title: "Diagnosing slow llama.cpp and whisper.cpp Vulkan performance with GGML_VK_PERF_LOGGER=1"
description: "How to profile ggml-vulkan kernels using GGML_VK_PERF_LOGGER=1, map slow ops to GLSL shaders, inspect RADV_DEBUG=shaderstats, and validate patches with spirv-val and VK_LAYER_KHRONOS_validation."
target_repo: "ggml-org/llama.cpp"
backend: "ggml-vulkan"
ops: ["FLASH_ATTN_EXT", "MUL_MAT", "MUL_MAT_ID", "MUL_MAT_VEC", "NORM", "CONV_1D"]
---

# Diagnosing slow llama.cpp and whisper.cpp Vulkan performance with `GGML_VK_PERF_LOGGER=1`

When `llama.cpp` or `whisper.cpp` runs slower than expected on Vulkan, CLI flag tweaks (`-ngl`, `-fa`, `-b`) only go so far. The built-in `GGML_VK_PERF_LOGGER=1` profiler prints per-dispatch GPU timing directly from `ggml-vulkan`, showing which op family and tensor shape actually consume runtime.

Every command below works with stock `llama.cpp` or `whisper.cpp` binaries. You do not need to install `vk-evolve` to run them.

## 1. Capture a per-op Vulkan timing log

Run `llama-bench` (or `whisper-bench` / `whisper-cli`) with `GGML_VK_PERF_LOGGER=1` enabled:

```bash
# llama.cpp prompt processing and token generation
GGML_VK_PERF_LOGGER=1 llama-bench \
  -m qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 \
  2>&1 | tee vk-perf.log

# whisper.cpp decoder and encoder breakdown
GGML_VK_PERF_LOGGER=1 whisper-bench -m ggml-large-v3-turbo-q5_0.bin -t 8 \
  2>&1 | tee whisper-perf.log
```

To summarize a saved log by op family automatically, you can pass it to `vk-evolve`:

```bash
vk-evolve profile --log vk-perf.log
```

On multi-GPU or iGPU+dGPU systems, set `GGML_VK_VISIBLE_DEVICES=0` (or pass `--gpu <index>` after checking `vk-evolve doctor`) so timings come from the intended device.

## 2. Map `GGML_VK_PERF_LOGGER` ops to `ggml-vulkan` shaders

Each logged op maps to a specific dispatch path in `ggml/src/ggml-vulkan/ggml-vulkan.cpp` and a shader under `ggml/src/ggml-vulkan/vulkan-shaders/`:

| Logged op | Workload phase | Primary shaders | Common consumer-GPU bottlenecks |
| --- | --- | --- | --- |
| `FLASH_ATTN_EXT` | Long-context prefill and decode | `flash_attn.comp` (scalar), `flash_attn_cm1.comp` (coopmat1), `flash_attn_cm2.comp` (coopmat2) | Scalar RDNA 2 path spilling Q/K to LDS or missing `exp2()`/`fma()`; coopmat tile size mismatch on RDNA 3 and Intel Arc |
| `MUL_MAT` (`n > 1`) | Prompt processing (`pp512`, `pp2048`, `pp4096`) | `mul_mmq.comp` (integer-dot), `mul_mmq_cm1.comp` (coopmat1), `mul_mm.comp` (float) | Medium `64x64` tile fallback on non-coopmat GPUs, LDS bank conflicts, `Q5_K`/`Q6_K` shared-memory occupancy limits, missing `split_k`, `bf16` fallback on RDNA 3 |
| `MUL_MAT` (`n == 1`) | Single-token decode (`tg128`) | `mul_mat_vec_q.comp` (MMVQ), `mul_mat_vec.comp` (float dequant) | Small workgroup size (`DMMV_WG_SIZE_SUBGROUP` = 32 threads) under-occupying CUs on long `K`; `quantize_q8_1` overhead on short `K` |
| `MUL_MAT_ID` | MoE prefill and decode | `mul_mmq.comp` (`MUL_MAT_ID`), `mul_mat_vec_q.comp` | Forced `BK_STEP=1`, small `mmqid` tiles, LDS bank conflicts |
| `NORM`, `MUL`, `ADD` | `whisper.cpp` decoder layers | `norm.comp`, `mul.comp`, `add.comp`, `rms_norm.comp` | Unfused launch overhead per token when sequence length is 1 |

## 3. Inspect shader register pressure and spills (Linux Mesa RADV)

On AMD Linux (Mesa RADV), `RADV_DEBUG=shaderstats` prints VGPR count, SGPR count, LDS usage, and scratch (register spill) bytes when pipelines compile:

```bash
RADV_DEBUG=shaderstats llama-bench \
  -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512 -n 16 -r 1 \
  2>&1 | grep -E "ShaderStats|Scratch|VGPR|LDS"
```

Any non-zero `Scratch` value in a hot `flash_attn` or `mul_mmq` kernel usually explains a large throughput cliff.

## 4. Validate every shader change before trusting timings

Micro-benchmark or end-to-end speedups do not count until the shader passes static verification, Vulkan validation layers, and CPU-reference numeric checks:

1. Compile and validate SPIR-V statically for every affected specialization variant:
   ```bash
   glslc -fshader-stage=compute -O -I ggml/src/ggml-vulkan/vulkan-shaders \
     ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq.comp -o /tmp/test.spv
   spirv-val /tmp/test.spv
   ```
2. Run targeted `test-backend-ops test` (never `perf` or `grad` on GPUs sensitive to transient power spikes) with `VK_LAYER_KHRONOS_validation` enabled:
   ```bash
   VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
     ./build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT -p 'type_a=q4_K,m=128,n=256,k=4096'
   ```
3. Confirm `val_errors=0` and zero NaN/Inf outputs on a short end-to-end `llama-bench` run with validation enabled.
4. Measure stock vs. patched back-to-back on the exact same commit SHA, model file, and GPU power profile. Keep operator-level speedups separate from end-to-end `llama-bench` throughput changes.

## 5. Check GPU clocks before blaming a shader

On Linux with `amdgpu`, the default `BOOTUP_DEFAULT` (`auto`) power profile can ramp VRAM clocks differently than locked `COMPUTE` mode during short decode bursts. Record your `pp_dpm_mclk` state and power profile, and compare stock vs. patched under the same clock mode. See the [AMD RDNA 2 guide](gpus/amd-rdna2.md) for the exact `pp_dpm_mclk` check.
