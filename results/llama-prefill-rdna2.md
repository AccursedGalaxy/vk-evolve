# `llama.cpp` RDNA 2 quantized prefill (`mul_mmq`) optimization results

## Environment

- Date: 2026-12-10
- GPU: AMD Radeon RX 6800 XT (RADV NAVI21 / `gfx1030`, 16 GB VRAM, Wave32/64, 64 KB LDS, `VK_KHR_shader_integer_dot_product`, no `VK_KHR_cooperative_matrix`)
- CPU: AMD Ryzen 7 5800X (8c/16t)
- Driver / Vulkan: Mesa 26.2.5-arch1.1, Vulkan API 1.4.354, `VK_LAYER_KHRONOS_validation 1.4.363`, `glslc 2026.4`
- Kernel: Linux `7.2.8-9-omarchy`
- `llama.cpp` base commit: `efa8709c5421c9c9303aeab8e3a30efa5534c118` (stock and patched `llama-bench` both measured natively on `efa8709c5421`)
- Patch: [`results/llama-prefill-rdna2.patch`](llama-prefill-rdna2.patch)

## Root causes in stock `ggml-vulkan`

1. `device->mul_mat_l` (and therefore `device->mul_mat_l_int`) is gated on `device->coopmat_support` for AMD. RDNA 2 has integer dot product (`v_dot4_i32_i8`) without cooperative matrix support, so all quantized prefill stayed on the medium `64x64` (`BLOCK_SIZE=128`) tile. For K-quants (`WMITER=1, TM=2`), each B block read from LDS only fed 2 A blocks.
2. `mul_mmq.comp` mapped threads to `buf_a` and `buf_b` with `tiwr * TM + cr` and `tiwc * TN + cc`. Because `block_a_cache` and `block_b_cache` are 5 or 9 dwords wide, multiplying lane indices by `TM=4` or `TN=2` caused 4-way and 2-way LDS bank conflicts and stride-`TM` global output stores.
3. For `Q5_K` and `Q6_K`, `block_a_cache` is 9 dwords wide (`QUANT_R_MMQ=1`). At `BM=128, BN=128, BK_STEP=4`, shared memory reached 36,864 bytes, limiting occupancy to 1 workgroup per CU on 64 KB LDS.
4. `ggml_vk_guess_split_k` excluded `AMD_RDNA2` from the RDNA `split_k` path, leaving small-batch prefill (`n <= 32`) and 64-tile dispatches (`m=2048, n=512` on 72 CUs) under-occupied.

## Changes

1. `ggml/src/ggml-vulkan/ggml-vulkan.cpp`:
   - Extend `ggml_vk_amd_large_tile_supported(device, type, integer_dot)` so discrete non-GCN AMD GPUs with `integer_dot_product` and without `coopmat_support` enable `mul_mat_l_int` for the 14 integer-dot MMQ types (`Q2_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `MXFP4`, `IQ4_NL`, `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_S`) while keeping `Q4_0` on the medium `64x64` tile and leaving float/dequant `mul_mat_l` disabled.
   - Use `BLOCK_SIZE=256` large MMQ tiles on those GPUs: `128x64` (`WM=32, WN=32, WMITER=2, TM=2, TN=2, WARP=32`) for standard and IQ quants (keeps LDS at 27,648 bytes for 2 workgroups per CU and `sums` at 32 floats per thread) and `128x128` (`WM=32, WN=64, WMITER=1, TM=4, TN=2, WARP=32`) for K-quants (keeps `Q4_K` at 28,672 bytes LDS and 128 VGPRs).
   - Include `AMD_RDNA2` in `ggml_vk_guess_split_k` (enabling the existing `n <= 32` small-batch and `1` to `4/3` CU-wave two-wave `split_k` branches), and add a `2/3` to `1` CU-wave rule splitting `K` by 2 (`k >= 2048`) or 3 (`k >= 4096`) on `AMD_RDNA2`.
   - Update `ggml_vk_matmul_int_shmem_support` to account for `BK_STEP=2` on `Q5_K` and `Q6_K`.
2. `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq.comp`:
   - Switch thread-to-tile indexing from `tiwr * TM + cr` and `tiwc * TN + cc` to `cr * (WSUBM / TM) + tiwr` and `cc * (WSUBN / TN) + tiwc`. Adjacent lanes read at coprime 5- or 9-dword strides in LDS (zero bank conflicts) and write contiguous `data_d` floats.
3. `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_shmem_types.glsl`:
   - Set `BK_STEP=2` for non-`MUL_MAT_ID` `Q5_K` and `Q6_K`, cutting shared memory from 36,864 bytes to 18,432 bytes on `128x128` tiles.

## Scope and limits

- Tile selection (`ggml_vk_amd_large_tile_supported`) applies to any discrete non-GCN AMD device with `integer_dot_product` and without `coopmat_support` (such as RDNA 1 parts with accelerated integer dot, RDNA 3/4 when coopmat is unavailable or disabled, or unrecognized AMD architectures). Only `mul_mat_l_int` is enabled; float/dequant `mul_mat_l` remains off on these devices.
- Shader changes (`mul_mmq.comp`, `mul_mmq_shmem_types.glsl`) for LDS/store indexing and `BK_STEP=2` on non-`MUL_MAT_ID` `Q5_K`/`Q6_K` apply to every vendor and device that runs the integer-dot `mul_mmq` shader.
- The `split_k` tuning in `ggml_vk_guess_split_k` applies to `AMD_RDNA2` only.
- Only AMD Radeon RX 6800 XT on Mesa RADV 26.2.5 was tested. Other AMD generations, Intel/NVIDIA GPUs, and Windows drivers are unmeasured.

## End-to-end `llama-bench` results (`efa8709c5421`, `Vulkan0`, `-fa 1`, `-r 3 --delay 1`)

Model: `qwen2.5-3b-instruct-q4_k_m.gguf` (1.95 GiB, 3.40 B params, 36 layers, `Q4_K` + `Q6_K` weights).

| Test | Stock `efa8709` (t/s) | Patched `efa8709` (t/s) | Gain |
| --- | ---: | ---: | ---: |
| `pp512` | 3676.88 ± 0.99 | 4207.06 ± 24.28 | +14.4% |
| `pp2048` | 3364.22 ± 0.45 | 3791.39 ± 1.25 | +12.7% |
| `pp4096` | 3041.87 ± 1.81 | 3391.66 ± 1.51 | +11.5% |
| `tg128` | 173.82 ± 0.07 | 173.72 ± 0.10 | -0.1% |

## Correctness and Vulkan validation (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`)

All checks compared against the CPU reference backend with `val_errors=0` and `non_finite=0`:

- Refreshed on `efa8709c5421` (narrow guarded `test-backend-ops test` runs, <= 5 shapes per invocation):
  - Large-tile `MUL_MAT` (`q8_0` `3968x512x1024`, `q4_K` `3968x512x1024` and `128x256x4096`, `q4_0` `576x512x576` and `128x128x4096`): 5/5 passed.
  - `q5_K`, `q6_K`, `iq4_xs` (`m=1, n=64, k=256`): 3/3 passed.
  - `q5_K`, `iq4_xs` (`m=4096, n=8, k=1024` and `m=1023, n=8, k=4096`): 4/4 passed.
  - End-to-end `llama-bench -fa 1 -p 512 -n 16 -r 1` on `qwen2.5-3b-instruct-q4_k_m.gguf`: 0 validation errors.
- Earlier full-matrix sweep on `756aea708a09` (same patch, before narrowing `test-backend-ops` runs for PSU OCP safety):
  - `MUL_MAT` K-quants (`q2_K`, `q3_K`, `q4_K`, `q5_K`, `q6_K`): 381/381 passed.
  - `MUL_MAT` standard and IQ quants (`q2_0`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `iq4_xs`, `iq4_nl`, `iq3_s`, `mxfp4`): 782/782 passed.
  - `MUL_MAT_ID` quantized (`q4_K`, `q5_K`, `q6_K`, `q8_0`, `iq4_xs`, `q4_0`): 434/434 passed.

## Earlier per-quant `MUL_MAT` breakdown (`756aea7` vs `de96f03`, historical)

These per-quant numbers were captured on `756aea7` (stock baseline `de96f03`) before `test-backend-ops perf` was blocked in `benchmarks/safe_gpu_run.sh` due to PSU OCP transient trip risk on RX 6800 XT. They were not re-run on `efa8709`.

| Shape (`MUL_MAT`, `type_b=f32`, `m=4096, k=14336`) | Stock (us) | Stock (TFLOPS) | Patched (us) | Patched (TFLOPS) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q4_K`, `n=512` | 2,516.20 | 23.90 | 2,159.28 | 27.85 | 1.17x (+16.5%) |
| `q5_K`, `n=512` | 3,339.78 | 18.00 | 2,564.49 | 23.45 | 1.30x (+30.2%) |
| `q6_K`, `n=512` | 3,383.19 | 17.77 | 2,714.38 | 22.15 | 1.25x (+24.6%) |
| `q8_0`, `n=512` | 2,599.38 | 23.13 | 2,291.82 | 26.24 | 1.13x (+13.4%) |
| `iq4_xs`, `n=512` | 2,436.96 | 24.67 | 2,209.07 | 27.22 | 1.10x (+10.3%) |
| `q4_0`, `n=512` | 2,104.90 | 28.57 | 2,101.47 | 28.61 | 1.00x (+0.2%) |
| `q4_K`, `n=16` | 450.73 | 4.17 | 205.04 | 9.16 | 2.20x (+119.8%) |
| `q4_K`, `n=32` | 459.60 | 8.18 | 225.67 | 16.65 | 2.04x (+103.7%) |

## Reproduction commands

```bash
# End-to-end llama-bench (guarded)
./benchmarks/safe_gpu_run.sh --timeout 90 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -p 512,2048,4096 -n 128 -r 3 --delay 1

# Narrow correctness + Vulkan validation checks (<= 5 shapes per invocation)
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./benchmarks/safe_gpu_run.sh --timeout 45 --cooldown 2 -- \
  ./build/llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT \
  -p 'type_a=(q4_K|q8_0|q4_0),type_b=f32,m=(3968|128|576),n=(512|256|128),k=(1024|4096|576),bs=\[1,1\]'
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./benchmarks/safe_gpu_run.sh --timeout 45 --cooldown 2 -- \
  ./build/llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT \
  -p 'type_a=(q5_K|q6_K|iq4_xs),type_b=f32,m=1,n=64,k=256,bs=\[1,1\]'
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./benchmarks/safe_gpu_run.sh --timeout 45 --cooldown 2 -- \
  ./build/llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT \
  -p 'type_a=(q5_K|iq4_xs),type_b=f32,m=(4096|1023),n=8,k=(1024|4096),bs=\[1,1\]'

# End-to-end Vulkan validation
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./benchmarks/safe_gpu_run.sh --timeout 60 --cooldown 2 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -p 512 -n 16 -r 1
```
