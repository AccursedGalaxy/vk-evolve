# `llama.cpp` RDNA 2 quantized prefill (`mul_mmq`) optimization results

## Environment

- Date: 2026-12-09
- GPU: AMD Radeon RX 6800 XT (RADV NAVI21 / `gfx1030`, 16 GB VRAM, Wave32/64, 64 KB LDS, `VK_KHR_shader_integer_dot_product`, no `VK_KHR_cooperative_matrix`)
- CPU: AMD Ryzen 7 5800X (8c/16t)
- Driver / Vulkan: Mesa 26.2.5-arch1.1, Vulkan API 1.4.354, `VK_LAYER_KHRONOS_validation 1.4.363`, `glslc 2026.4`
- Kernel: Linux `7.2.8-9-omarchy`
- `llama.cpp` base commit: `de96f03cdc2114d6f00a2eae251e8ec800957907`
- Patch: [`results/llama-prefill-rdna2.patch`](llama-prefill-rdna2.patch)

## Root causes found in stock `ggml-vulkan`

1. `device->mul_mat_l` (and therefore `device->mul_mat_l_int`) is gated on `device->coopmat_support` for AMD. RDNA 2 has integer dot product (`v_dot4_i32_i8`) without cooperative matrix support, so all quantized prefill stayed on the medium `64x64` (`BLOCK_SIZE=128`) tile. For K-quants (`WMITER=1, TM=2`), each B block read from LDS only fed 2 A blocks.
2. `mul_mmq.comp` mapped threads to `buf_a` and `buf_b` with `tiwr * TM + cr` and `tiwc * TN + cc`. Because `block_a_cache` and `block_b_cache` are 5 or 9 dwords wide, multiplying lane indices by `TM=4` or `TN=2` caused 4-way and 2-way LDS bank conflicts and stride-`TM` global output stores.
3. For `Q5_K` and `Q6_K`, `block_a_cache` is 9 dwords wide (`QUANT_R_MMQ=1`). At `BM=128, BN=128, BK_STEP=4`, shared memory reached 36,864 bytes, limiting occupancy to 1 workgroup per CU on 64 KB LDS.
4. `ggml_vk_guess_split_k` excluded `AMD_RDNA2` from the RDNA `split_k` path, leaving small-batch prefill (`n <= 32`) and 64-tile dispatches (`m=2048, n=512` on 72 CUs) under-occupied.

## Changes

1. `ggml/src/ggml-vulkan/ggml-vulkan.cpp`:
   - Enable `device->mul_mat_l_int` for discrete non-GCN AMD GPUs with `integer_dot_product` and without `coopmat_support`.
   - Use `BLOCK_SIZE=256` large MMQ tiles on those GPUs: `128x64` (`WM=32, WN=32, WMITER=2, TM=2, TN=2, WARP=32`) for standard and IQ quants (keeps LDS at 27,648 bytes for 2 workgroups per CU and `sums` at 32 floats per thread) and `128x128` (`WM=32, WN=64, WMITER=1, TM=4, TN=2, WARP=32`) for K-quants (keeps `Q4_K` at 28,672 bytes LDS and 128 VGPRs).
   - Include `AMD_RDNA2` in `ggml_vk_guess_split_k`, and split `K` by 2 (`k >= 2048`) or 3 (`k >= 4096`) when `m_tiles * n_tiles` falls between `2/3` and `1` CU wave.
   - Update `ggml_vk_matmul_int_shmem_support` to account for `BK_STEP=2` on `Q5_K` and `Q6_K`.
2. `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq.comp`:
   - Switch thread-to-tile indexing from `tiwr * TM + cr` and `tiwc * TN + cc` to `cr * (WSUBM / TM) + tiwr` and `cc * (WSUBN / TN) + tiwc`. Adjacent lanes read at coprime 5- or 9-dword strides in LDS (zero bank conflicts) and write contiguous `data_d` floats.
3. `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_shmem_types.glsl`:
   - Set `BK_STEP=2` for non-`MUL_MAT_ID` `Q5_K` and `Q6_K`, cutting shared memory from 36,864 bytes to 18,432 bytes on `128x128` tiles.

## `llama.cpp` `test-backend-ops` results (`Vulkan0`, RX 6800 XT)

### Correctness and Vulkan validation (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`)

All tests compared against the CPU reference backend with `val_errors=0` and `non_finite=0`:

- `MUL_MAT` K-quants (`q2_K`, `q3_K`, `q4_K`, `q5_K`, `q6_K`): 378/378 passed.
- `MUL_MAT` standard and IQ quants (`q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `iq4_xs`, `iq4_nl`, `iq3_s`, `mxfp4`): 704/704 passed.
- `MUL_MAT_ID` quantized (`q4_K`, `q5_K`, `q6_K`, `q8_0`, `iq4_xs`, `q4_0`): 434/434 passed.
- End-to-end `llama-bench -p 512 -n 16 -r 1` on `qwen2.5-3b-instruct-q4_k_m.gguf`: 0 validation errors.

### Performance (`test-backend-ops perf`, guarded via `benchmarks/safe_gpu_run.sh`)

| Shape (`MUL_MAT`, `type_b=f32`, `m=4096, k=14336`) | Stock (us) | Stock (TFLOPS) | Patched (us) | Patched (TFLOPS) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `q4_K`, `n=512` | 2,516.20 | 23.90 | 2,159.71 | 27.84 | 1.16x (+16.5%) |
| `q5_K`, `n=512` | 3,339.78 | 18.00 | 2,566.85 | 23.43 | 1.30x (+30.2%) |
| `q6_K`, `n=512` | 3,383.19 | 17.77 | 2,709.88 | 22.19 | 1.25x (+24.9%) |
| `q8_0`, `n=512` | 2,599.38 | 23.13 | 2,289.73 | 26.26 | 1.14x (+13.5%) |
| `iq4_xs`, `n=512` | 2,436.96 | 24.67 | 2,209.10 | 27.22 | 1.10x (+10.3%) |
| `q4_0`, `n=512` | 2,104.90 | 28.57 | 2,130.16 | 28.23 | 0.99x (-1.2%) |
| `q4_K`, `n=16` | 450.73 | 4.17 | 205.15 | 9.16 | 2.20x (+119.7%) |
| `q4_K`, `n=32` | 459.60 | 8.18 | 225.64 | 16.65 | 2.04x (+103.5%) |

## End-to-end `llama-bench` results (`Qwen2.5-3B-Instruct Q4_K_M`, `Vulkan0`, `-fa 1`, `-r 3 --delay 1`)

Model: `qwen2.5-3b-instruct-q4_k_m.gguf` (1.95 GiB, 3.40 B params, 36 layers, `Q4_K` + `Q6_K` weights).

| Test | Stock (t/s) | Patched (t/s) | Gain |
| --- | ---: | ---: | ---: |
| `pp512` | 3692.10 ± 14.56 | 4225.22 ± 44.01 | +14.4% |
| `pp2048` | 3373.89 ± 0.88 | 3798.21 ± 0.92 | +12.6% |
| `pp4096` | 3048.99 ± 2.05 | 3398.89 ± 0.82 | +11.5% |
| `tg128` | 173.59 ± 0.15 | 173.78 ± 0.12 | +0.1% |

## Reproduction commands

```bash
# End-to-end llama-bench
./benchmarks/safe_gpu_run.sh --timeout 90 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -p 512,2048,4096 -n 128 -r 3 --delay 1

# Quantized prefill perf (4 shapes per invocation)
./benchmarks/safe_gpu_run.sh --timeout 30 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/test-backend-ops perf -b Vulkan0 -o MUL_MAT \
  -p 'type_a=(q8_0|q4_K|q5_K|q6_K),type_b=f32,m=4096,n=512,k=14336,bs=\[1,1\]'
./benchmarks/safe_gpu_run.sh --timeout 30 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/test-backend-ops perf -b Vulkan0 -o MUL_MAT \
  -p 'type_a=(iq4_xs|q4_0),type_b=f32,m=4096,n=512,k=14336,bs=\[1,1\]|type_a=q4_K,type_b=f32,m=4096,n=(16|32),k=14336,bs=\[1,1\]'

# Correctness + Vulkan validation
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./benchmarks/safe_gpu_run.sh --timeout 45 --cooldown 2 -- \
  ./build/llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT \
  -p 'type_a=(q2_K|q3_K|q4_K|q5_K|q6_K),type_b=f32,'
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./benchmarks/safe_gpu_run.sh --timeout 45 --cooldown 2 -- \
  ./build/llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT \
  -p 'type_a=(q4_0|q4_1|q5_0|q5_1|q8_0|iq4_xs|iq4_nl|iq3_s|mxfp4),type_b=f32,'
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./benchmarks/safe_gpu_run.sh --timeout 45 --cooldown 2 -- \
  ./build/llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT_ID \
  -p 'type_a=(q4_K|q5_K|q6_K|q8_0|iq4_xs|q4_0),type_b=f32,'
```
