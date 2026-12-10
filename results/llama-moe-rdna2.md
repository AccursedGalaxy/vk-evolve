# `llama.cpp` RDNA 2 MoE (`MUL_MAT_ID`) Vulkan audit and prefill optimization

This report profiles `ggml-vulkan` Mixture-of-Experts (`MUL_MAT_ID` and `MUL_MAT_ID_VEC`) execution on an AMD Radeon RX 6800 XT (RDNA 2) using `OLMoE-1B-7B-0125-Instruct-Q4_K_M`, isolates four prefill and decode bottlenecks, and verifies a targeted `mul_mmq` prefill patch ([results/llama-moe-rdna2.patch](llama-moe-rdna2.patch)).

## Environment

- Date: 2026-12-10
- CPU: AMD Ryzen 7 5800X (8c/16t, 32 GB DDR4)
- GPU: AMD Radeon RX 6800 XT (`RADV NAVI21`, `gfx1030`, 16 GB VRAM, 512 GB/s GDDR6, Wave32/64, 64 KB LDS, no `VK_KHR_cooperative_matrix`)
- GPU clocks: `power_dpm_force_performance_level=manual`, `pp_power_profile_mode=5 (COMPUTE)`, `pp_dpm_mclk` state 3 (`1000 MHz`)
- Driver / Vulkan: Mesa `26.2.5-arch1.1` (RADV), Vulkan API `1.4.354`
- `llama.cpp` commit: `efa8709` (stock vs. [results/llama-moe-rdna2.patch](llama-moe-rdna2.patch))
- Model: `OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf` (3.92 GiB, 6.92 B total / 1.7 B active params, 16 layers, 64 experts, top-8 active, `Q4_K` + `Q6_K` weights)

## Findings from stock `efa8709` profiling

On stock `efa8709`, `MUL_MAT_ID` accounts for 68.8% of `pp512` GPU kernel time (53,589 us of 77,847 us) and `MUL_MAT_ID_VEC` accounts for 49.3% of `tg128` GPU kernel time (1,244 to 1,355 us per token).

Three shader and dispatch gaps stood out in `ggml-vulkan`:

1. **`BK_STEP` hardcoded to `1` for `MUL_MAT_ID` (`mul_mmq.comp`):**
   Dense `mul_mmq` uses `BK_STEP = 4`, while `MUL_MAT_ID` forced `BK_STEP = 1`. That quadruples workgroup `barrier()` calls along `K` (64 barriers per `K=2048` tile instead of 16) even though `64x64` `Q6_K` at `BK_STEP = 4` only needs 19.25 KiB of shared memory.
2. **LDS bank conflicts in `mul_mmq.comp`:**
   Thread-to-tile indexing (`tiwr * TM + cr`, `tiwc * TN + cc`) hits LDS bank conflicts on both dense `MUL_MAT` and `MUL_MAT_ID`. Switching to strided indexing (`cr * (WSUBM / TM) + tiwr`, `cc * (WSUBN / TN) + tiwc`) matches the dense prefill optimization in [results/llama-prefill-rdna2.patch](llama-prefill-rdna2.patch).
3. **`mul_mat_id_l` disabled on AMD (`ggml-vulkan.cpp`):**
   Stock `ggml-vulkan` sets `device->mul_mat_id_l[i] = false` for all AMD GPUs, keeping RDNA 2 on the 128-thread `64x64` tile (`m_warptile_mmqid_int*`). Enabling an `AMD_RDNA2`-only 256-thread `128x64` integer-dot tile (`BM=128, BN=64, TM=4, TN=2`, 28.25 KiB LDS for `Q6_K` at `BK_STEP=4`) doubles M-tile reuse without increasing N-dimension sparsity waste.

## Patch summary ([results/llama-moe-rdna2.patch](llama-moe-rdna2.patch))

- `mul_mmq.comp`: remove the `#ifdef MUL_MAT_ID #define BK_STEP 1` override so `MUL_MAT_ID` uses `BK_STEP = 4`, and apply bank-conflict-free LDS indexing (`cr * (WSUBM / TM) + tiwr`, `cc * (WSUBN / TN) + tiwc`).
- `mul_mmq_shmem_types.glsl`: set `BK_STEP = 2` for dense `Q5_K` and `Q6_K` (`#ifndef MUL_MAT_ID`) so dense `128x128` tiles stay under 32 KiB LDS while `MUL_MAT_ID` (`64x64` / `128x64`) uses `BK_STEP = 4`.
- `ggml-vulkan.cpp`: update `ggml_vk_matmul_int_shmem_support` to match the new `BK_STEP`, and add an `AMD_RDNA2`-only `128x64` `l_warptile_mmqid_int` / `l_warptile_mmqid_int_k` tile (256 threads, `TM=4, TN=2`) with matching `wg_denoms = {128, 64, 1}`.

## End-to-end `llama-bench` results (`COMPUTE` clocks)

Command (run through `./benchmarks/safe_gpu_run.sh` without `GGML_VK_PERF_LOGGER`):

```sh
./build/llama.cpp/build/bin/llama-bench \
  -m build/models/olmoe-1b-7b-0125-instruct-q4_k_m.gguf \
  -fa 1 -ctk f16 -ctv f16 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1
```

| Test | Stock `efa8709` (t/s) | Patched (t/s) | Delta |
| --- | ---: | ---: | ---: |
| `pp2048 @ d=0` | `5817.46 ± 7.02` | `6273.55 ± 9.56` | +7.84% |
| `pp512 @ d=0` | `6361.99 ± 200.63` | `6940.89 ± 299.51` | +9.10% (noisy, ±3–4%) |
| `tg128 @ d=0` | `380.60 ± 0.39` | `380.83 ± 0.33` | +0.06% (neutral) |
| `pp2048 @ d=4096` | `4304.59 ± 22.60` | `4537.39 ± 18.90` | +5.41% |
| `pp512 @ d=4096` | `4765.27 ± 120.94` | `4990.06 ± 73.91` | +4.72% |
| `tg128 @ d=4096` | `254.51 ± 0.43` | `254.56 ± 0.15` | +0.02% (neutral) |

## Prefill ablation (`pp2048 @ d=0`, `COMPUTE` clocks)

| Variant | `pp2048` (t/s) | Delta vs. stock | Notes |
| --- | ---: | ---: | --- |
| Stock `efa8709` (`64x64`, `BK_STEP=1`) | `5817.46 ± 7.02` | baseline | `mul_mat_id_l` disabled on AMD |
| `64x64`, `BK_STEP=2` | `6011.46 ± 3.22` | +3.33% | 1-line barrier reduction |
| `128x64`, `BK_STEP=2` (stock LDS) | `5984.43 ± 4.50` | +2.87% | Slightly behind `64x64` without LDS fix |
| `128x64`, `BK_STEP=2` + LDS indexing | `6104.05 ± 6.39` | +4.93% | Strided LDS indexing unlocks `128x64` |
| `128x32`, `BK_STEP=4` + LDS indexing | `5951.20 ± 4.49` | +2.30% | Halving `BN` doubles A-matrix reads |
| `64x64`, `BK_STEP=4` + LDS indexing | `6219.56 ± 7.80` | +6.91% | ~88% of total gain without tile change |
| `128x64`, `BK_STEP=4` + LDS indexing (final) | `6273.55 ± 9.56` | +7.84% | Best overall (+0.70% over `64x64`) |

## Per-op `pp512` breakdown (`GGML_VK_PERF_LOGGER=1`, steady-state second pass)

| Op | Calls | Stock (us) | Patched (us) | Delta | Stock TFLOPS | Patched TFLOPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MUL_MAT_ID q4_K m=1024 n=8 k=2048` (`gate`/`up`) | 30 | 34,007.0 | 30,199.5 | -11.2% | 15.15 | 17.06 |
| `MUL_MAT_ID q4_K m=2048 n=8 k=1024` (`down`) | 8 | 10,256.6 | 8,108.5 | -20.9% | 13.39 | 16.94 |
| `MUL_MAT_ID q6_K m=2048 n=8 k=1024` (`down`) | 7 | 9,325.1 | 8,870.9 | -4.9% | 12.89 | 13.55 |
| `MUL_MAT_ID` prefill subtotal | 45 | 53,588.7 | 47,178.9 | -12.0% | - | - |
| `MUL_MAT q4_K m=2048 n=512 k=2048` (dense attn) | 56 | 10,789.2 | 10,276.0 | -4.8% | 22.29 | 23.40 |
| `MUL_MAT q6_K m=2048 n=512 k=2048` (dense attn) | 8 | 2,469.6 | 1,867.2 | -24.4% | 13.91 | 18.40 |
| Total logged GPU time | - | 77,846.7 | 70,038.0 | -10.0% | - | - |

## MoE decode (`tg128`) findings (tested separately, not in patch)

Two decode hypotheses were measured on `OLMoE-1B-7B-0125-Instruct-Q4_K_M` under the same `COMPUTE` clocks:

- **Enabling `rm_id = 4` (4 rows/WG for `MUL_MAT_ID` MMVQ) on `AMD_RDNA2`:** `380.60 ± 0.39` to `380.39 ± 0.17 t/s` (-0.06%, neutral). Dropped.
- **Applying the `AMD_RDNA2` float-dequant heuristic from [results/llama-tg128-rdna2.patch](llama-tg128-rdna2.patch) (`k < 4096 || src0_type == GGML_TYPE_Q4_K` in `ggml_vk_should_use_mmvq`):** `380.60` to `387.93 ± 0.70 t/s` (+1.93%) at `d=0`, and `254.51` to `257.36 ± 0.55 t/s` (+1.12%) at `d=4096`. This confirms the dense `tg128` heuristic also improves MoE decode on RDNA 2 rather than regressing it.

## Correctness validation

Validated with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` through `./benchmarks/safe_gpu_run.sh` (17/17 shapes passed, 0 validation errors, 0 non-finite outputs, all CPU-reference tolerances passed):

- `MUL_MAT_ID` large tile (`128x64`, `m=512, n=129, k=256, skip=1`): `q4_0`, `q4_K`, `q8_0` (`b=0`, 3/3 OK) plus `q5_K`, `q6_K` (`b=0` and `b=1`, 4/4 OK; `Q5_K`/`Q6_K` were added to `test-backend-ops.cpp`'s `n=129` skipped-slot loop locally since stock `test-backend-ops` only registers `n=1, 32` for `other_types`)
- `MUL_MAT_ID` medium tile (`64x64`, `m=512, n=33/49, k=256`): `q4_K` (2/2 OK)
- `MUL_MAT_ID` small tile (`32x32`, `m=202, n=24, k=512`): `q4_K`, `q5_K`, `q6_K`, `q8_0` (4/4 OK)
- Dense `MUL_MAT` (`m=1000, n=21, k=2304`): `q4_K`, `q5_K`, `q6_K`, `q8_0` (4/4 OK)
- Patch applies cleanly to stock `efa8709` (`git apply --check`).

## Scope and limits

- Single-GPU measurement (RX 6800 XT / RDNA 2 on Mesa RADV) under locked `COMPUTE` clocks; `auto`-clock confirmation and other GPUs (RDNA 3/4, Intel Arc, NVIDIA) are unmeasured.
- Cross-GPU shader impact: `BK_STEP = 4` for `MUL_MAT_ID`, bank-conflict-free LDS indexing in `mul_mmq.comp`, and dropping dense `Q5_K`/`Q6_K` `BK_STEP` from `4` to `2` in `mul_mmq_shmem_types.glsl` affect every GPU running integer-dot `mul_mmq` (`ggml_vk_matmul_int_shmem_support` still gates larger tiles on devices with less than 32 KiB shared memory). Dense (non-MoE) end-to-end prefill was not benchmarked with this patch alone.
- The `128x64` `l_warptile_mmqid_int*` tile is gated strictly to `AMD_RDNA2`.
- Stacking note: [results/llama-moe-rdna2.patch](llama-moe-rdna2.patch) targets stock `efa8709` independently and does not stack cleanly on top of [results/llama-prefill-rdna2.patch](llama-prefill-rdna2.patch) (both edit the same `mul_mmq.comp` and `mul_mmq_shmem_types.glsl` hunks, and once `ggml_vk_amd_large_tile_supported` returns `true` for RDNA 2, the earlier AMD `else if` branch shadows the new `AMD_RDNA2` `mmqid` branch).
- Only `Q4_K_M` (`Q4_K` + `Q6_K`) end-to-end MoE throughput was benchmarked; larger MoE models and non-K quantizations (`Q4_0`, `Q8_0`, `IQ4_XS`) remain to be measured.
