# Scalar `bf16` `MUL_MAT` optimization (`llama.cpp` `ggml-vulkan`)

## Summary

GPUs without Vulkan `bf16` cooperative matrix support (all RDNA 2 GPUs, RDNA 3 on Mesa 25.x or default Mesa 26.x without `RADV_EXPERIMENTAL=bfloat16`, and other non-coopmat Vulkan devices) execute `bf16` `MUL_MAT` through the scalar FP32 fallback in `mul_mm.comp`.

[llama-bf16-scalar.patch](llama-bf16-scalar.patch) makes four targeted changes against stock `llama.cpp` `efa8709`:

1. Widens the non-`COOPMAT` `DATA_A_BF16` path in `mul_mm.comp` from `BK=16, BK_STEP=2, FLOAT_TYPEV2` to `BK=32, BK_STEP=4, FLOAT_TYPEV4` (matching `DATA_A_F32` and `DATA_A_F16`) and updates `tc_bf16_fb` `BK` from `16` to `32` in `ggml-vulkan.cpp`.
2. Adds a direct `{GGML_TYPE_BF16, GGML_TYPE_F32}` scalar pipeline (`matmul_bf16_f32` and `matmul_id*_bf16_f32`) so `f32` activations are read directly instead of running a `cpy_f32_bf16` -> `bf16_to_fp32` round-trip.
3. Re-enables `glslc -O` (`spirv-opt`) for non-coopmat `matmul*bf16*` shaders, which use `uint16_t` storage and bit shifts rather than `GL_EXT_bfloat16`.
4. Fixes `ggml_vk_matmul_shmem_support` to account for `sizeof(float)` shared memory on scalar `bf16` tiles when `device->fp16` is true and `!device->coopmat_bf16_support`, preventing 32 KB shared-memory GPUs from selecting an oversized `128x128` tile.

On an AMD RX 6800 XT (RDNA 2, Mesa RADV 26.2.5), this speeds up compute-heavy large-K `bf16` `MUL_MAT` shapes by **1.13x to 1.40x** (-11.8% to -28.6% GPU time), stays neutral within noise on short-K and unaligned shapes (`0.96x` to `0.98x` GPU time; `1.03x` wall-clock), and cuts numerical error against an FP64 CPU reference from `0.008–0.247` down to `5e-7–5.5e-5` by eliminating `f32 -> bf16` activation truncation.

## Environment

- GPU: AMD Radeon RX 6800 XT (RADV NAVI21, RDNA 2 / `gfx1030`, 16 GiB VRAM, Wave32, 64 KB LDS, no `VK_KHR_cooperative_matrix`)
- CPU: AMD Ryzen 7 5800X (8c/16t)
- Driver / Vulkan: Mesa RADV `26.2.5-arch1.1`, Vulkan API `1.4.354`, `glslc` `2026.4`
- Kernel: Linux `7.2.8-9-omarchy`
- `amdgpu` power profile: `auto` (`0 BOOTUP_DEFAULT`), `pp_dpm_mclk`: `3: 1000Mhz *`
- Target repo: stock `ggml-org/llama.cpp` commit `efa8709` (`efa8709c5421c9c9303aeab8e3a30efa5534c118`)
- Benchmark harness: standalone `ggml_mul_mat(bf16, f32)` micro-benchmark alternating two `f32` activation buffers (preventing `prealloc_y_last_tensor_used` from hiding `cpy_f32_bf16`), 5 warmup + 15 timed dispatches per shape with 200 ms cool-down between shapes, timed with `GGML_VK_PERF_LOGGER=1` and host `steady_clock`.

## Measured results (RX 6800 XT, `efa8709`)

### Operator timing (GPU timestamps and wall-clock median)

| Shape (`bf16` x `f32`) | Stock GPU med (us / TFLOPS) | Patched GPU med (us / TFLOPS) | GPU speedup | Stock wall med (us) | Patched wall med (us) | Wall speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `m=2048, n=128, k=4096` | 665.24 / 3.23 | 475.16 / 4.52 | **1.40x** (-28.6%) | 785.3 | 561.8 | **1.40x** |
| `m=4096, n=512, k=4096` | 2,438.96 / 7.04 | 1,813.92 / 9.47 | **1.34x** (-25.6%) | 2,560.0 | 1,923.9 | **1.33x** |
| `m=260, n=512, k=8192` | 518.72 / 4.20 | 457.56 / 4.77 | **1.13x** (-11.8%) | 620.1 | 542.8 | **1.14x** |
| `m=8192, n=512, k=256` | 280.32 / 7.65 | 287.28 / 7.46 | 0.98x (+2.5%) | 377.7 | 366.1 | 1.03x |
| `m=260, n=65, k=515` (`ALIGNED=0`) | 113.92 / 0.15 | 118.44 / 0.15 | 0.96x (+4.0%) | 215.1 | 208.7 | 1.03x |
| Control: `f32` `m=4096, n=512, k=4096` | 1,230.32 / 13.96 | 1,197.24 / 14.35 | 1.03x (-2.7%) | 1,348.8 | 1,285.5 | 1.05x |

Notes:
- On `m=8192, n=512, k=256` (only 8 `BK=32` iterations) and `m=260, n=65, k=515` (small unaligned shape), GPU timestamp differences (+2.5% and +4.0%) are within run-to-run clock variance under `auto` (the untouched `f32` control shifted by 2.7%), while wall-clock time improved by 3% due to removing the `cpy_f32_bf16` dispatch.
- These are operator-level timings, not end-to-end `llama-bench` token throughput. End-to-end impact depends on what fraction of a model's weights remain in `bf16` (for example, 49.4% to 52.8% of logged Vulkan `MUL_MAT` time in the RX 7900 XTX `Q6_K`/`Q8_0` dataset audited in [llama-rdna3-bf16-audit.md](llama-rdna3-bf16-audit.md)).

### Numerical accuracy vs. FP64 CPU reference

Because stock `ggml-vulkan` lacked a `{GGML_TYPE_BF16, GGML_TYPE_F32}` pipeline, it quantized `f32` activations down to 7-bit-mantissa `bf16` before unpacking them back to `fp32` inside `matmul_bf16`. Reading `f32` activations directly removes that truncation:

| Shape (`bf16` x `f32`) | Stock `max_abs_err` | Patched `max_abs_err` | Patched `non_finite` |
| --- | ---: | ---: | ---: |
| `m=260, n=512, k=8192` | `2.47e-1` | `5.46e-5` | `0` |
| `m=8192, n=512, k=256` | `7.72e-3` | `5.00e-7` | `0` |
| `m=4096, n=512, k=4096` | `1.23e-1` | `1.11e-5` | `0` |
| `m=2048, n=128, k=4096` | `1.23e-1` | `1.11e-5` | `0` |
| `m=260, n=65, k=515` | `1.57e-2` | `6.24e-6` | `0` |

## Verification

- `git apply --check results/llama-bf16-scalar.patch` on clean `llama.cpp` `efa8709`: PASS.
- `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation test-backend-ops test -b Vulkan0 -o MUL_MAT -p 'type_a=bf16,type_b=f32,m=100,n=(9|33|128),k=48'`: 3/3 PASS, 0 validation errors.
- `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation test-backend-ops test -b Vulkan0 -o MUL_MAT -p 'type_a=bf16,type_b=f32,m=16,n=(1|16),k=256'`: 8/8 PASS, 0 validation errors.
- `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` on all 5 benchmark shapes above: 5/5 PASS against FP64 CPU reference, `non_finite=0`, 0 validation errors.

## Scope and limits

- Touches cross-vendor scalar `bf16` `MUL_MAT` and `MUL_MAT_ID` paths (`mul_mm.comp`, `mul_mm_funcs.glsl`, `vulkan-shaders-gen.cpp`, `ggml-vulkan.cpp`). Does not touch `COOPMAT` (`matmul_bf16_cm1`) or `COOPMAT2` (`matmul_bf16_cm2`) shaders.
- Measured only on AMD RX 6800 XT (RDNA 2, Mesa RADV `26.2.5`, `auto` power profile). Runtime performance on RDNA 3 (Mesa 25.x fallback), Intel Arc, NVIDIA, and `MUL_MAT_ID` `bf16` shapes is not yet measured.
- On RDNA 3 GPUs running Mesa 26.1+, enabling native `bf16` cooperative matrix via `RADV_EXPERIMENTAL=bfloat16` (deprecated alias `RADV_PERFTEST=bfloat16` on Mesa 26.1–26.2, removed in 26.3), if hardware BF16 precision is acceptable for the workload, will outperform any scalar FP32 fallback.
