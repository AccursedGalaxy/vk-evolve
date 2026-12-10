# `llama.cpp` RDNA 2 token generation (`tg128`) optimization on RX 6800 XT

This report records the `ggml-vulkan` single-token decode (`tg128`) tuning results on an AMD Radeon RX 6800 XT under locked `COMPUTE` clocks, building on the baseline profile in [results/llama-tg128-baseline-rdna2.md](llama-tg128-baseline-rdna2.md).

## Environment

- Date: 2026-12-10
- CPU: AMD Ryzen 7 5800X (8c/16t, 32 GB DDR4)
- GPU: AMD Radeon RX 6800 XT (`RADV NAVI21`, `gfx1030`, 16 GB VRAM, 512 GB/s GDDR6 theoretical bandwidth, 128 MB Infinity Cache, Wave32/64, 64 KB LDS, no `VK_KHR_cooperative_matrix`)
- GPU clocks: `power_dpm_force_performance_level=manual`, `pp_power_profile_mode=COMPUTE`, 1000 MHz VRAM (`pp_dpm_mclk` state 3), 2430 MHz SCLK (`pp_dpm_sclk` state 1)
- Driver / Vulkan: Mesa `26.2.5-arch1.1` (RADV), Vulkan API `1.4.354`
- `llama.cpp` commit: `efa8709` (stock vs. [results/llama-tg128-rdna2.patch](llama-tg128-rdna2.patch))
- Model: `qwen2.5-3b-instruct-q4_k_m.gguf` (1.95 GiB, 3.40 B params, 36 layers, GQA 16Q/2KV, `hsk=hsv=128`, `Q4_K` + `Q6_K` weights, 1.923 GB of matrix weights read per token)

## Patch summary ([results/llama-tg128-rdna2.patch](llama-tg128-rdna2.patch))

Two strictly `AMD_RDNA2`-gated heuristics in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`:

1. **`DMMV_WG_SIZE_LARGE` for small-M, long-K shapes (`ggml_vk_get_dequantize_mul_mat_vec`):**
   - Enable `DMMV_WG_SIZE_LARGE` (128 threads = 4 waves/WG with hybrid subgroup + shared-memory reduction) on `AMD_RDNA2` when `m <= 4096 && k >= 4096`.
   - Stock `ggml-vulkan` only enabled `DMMV_WG_SIZE_LARGE` for NVIDIA (Turing+) and Intel, leaving AMD on `DMMV_WG_SIZE_SUBGROUP` (32 threads). On `m=2048, k=11008` (`down` projections), 4 waves/WG improves CU occupancy and cuts `down` latency by 9.5% (`q6_K`) to 10.1% (`q4_K`).
   - Requiring `k >= 4096` keeps short-K shapes (`k=2048`, such as `Q`/`O` and `K`/`V`) on `DMMV_WG_SIZE_SUBGROUP`, avoiding hybrid-reduction barrier overhead where each thread only processes 1 to 2 superblocks.
2. **Float-dequant preference for `k < 4096` and `Q4_K` single-token decode (`ggml_vk_should_use_mmvq`):**
   - Return `false` for `AMD_RDNA2` when `n == 1` and `(k < 4096 || src0_type == GGML_TYPE_Q4_K)` (keeping MMVQ active for `n > 1` batches).
   - Float dequant (`mul_mat_vec_q4_k.comp`, `rm_kq = 2` rows/WG) avoids `quantize_q8_1` dispatch + barrier overhead and reuses activation loads across 2 rows, speeding up `Q`/`O` (`m=2048, k=2048`) by 26.1% and `gate`/`up` (`m=11008, k=2048`) by 4.9%.

## Back-to-back `llama-bench` results (`-fa 1 -r 3 --delay 1`)

Measured back-to-back on stock `efa8709` vs. patched `efa8709` through `./benchmarks/safe_gpu_run.sh` without `GGML_VK_PERF_LOGGER`.

### Locked `COMPUTE` profile (`power_dpm_force_performance_level=manual`, 1000 MHz VRAM)

| KV cache | Test | Stock `efa8709` (t/s) | Patched (t/s) | Delta |
| --- | --- | ---: | ---: | ---: |
| `f16` / `f16` | `tg128 @ d=0` | `173.89 ± 0.05` | `183.80 ± 0.15` | +5.70% (+9.91 t/s) |
| `f16` / `f16` | `tg128 @ d=4096` | `162.62 ± 0.18` | `171.58 ± 0.25` | +5.51% (+8.96 t/s) |
| `q8_0` / `q8_0` | `tg128 @ d=0` | `164.98 ± 0.06` | `174.68 ± 0.05` | +5.88% (+9.70 t/s) |
| `q8_0` / `q8_0` | `tg128 @ d=4096` | `155.89 ± 0.30` | `164.58 ± 0.29` | +5.57% (+8.69 t/s) |
| `f16` / `f16` | `pp512 @ d=0` | `3700.67 ± 5.15` | `3701.42 ± 7.88` | +0.02% (neutral) |
| `f16` / `f16` | `pp512 @ d=4096` | `2549.32 ± 26.18` | `2548.37 ± 25.41` | -0.04% (neutral) |

At `d=0` (`f16` KV), effective model-weight bandwidth rises from 334.4 GB/s (65.3% of 512 GB/s) to 353.4 GB/s (69.0% of 512 GB/s).

### Default power settings (`power_dpm_force_performance_level=auto`, `pp_power_profile_mode=0 BOOTUP_DEFAULT`)

Confirmed after resetting `pp_power_profile_mode` to `0` (`BOOTUP_DEFAULT`) and `power_dpm_force_performance_level` to `auto` (`pp_dpm_mclk` 1000 MHz under load):

| KV cache | Test | Stock `efa8709` (t/s) | Patched (t/s) | Delta |
| --- | --- | ---: | ---: | ---: |
| `f16` / `f16` | `tg128 @ d=0` | `168.51 ± 0.12` | `177.39 ± 0.16` | +5.27% (+8.88 t/s) |
| `f16` / `f16` | `tg128 @ d=4096` | `157.22 ± 0.40` | `165.02 ± 0.49` | +4.96% (+7.80 t/s) |
| `q8_0` / `q8_0` | `tg128 @ d=0` | `160.02 ± 0.28` | `168.49 ± 0.10` | +5.29% (+8.47 t/s) |
| `q8_0` / `q8_0` | `tg128 @ d=4096` | `150.95 ± 0.45` | `158.51 ± 0.26` | +5.01% (+7.56 t/s) |
| `f16` / `f16` | `pp512 @ d=0` | `3591.91 ± 2.35` | `3596.36 ± 12.25` | +0.12% (neutral) |
| `f16` / `f16` | `pp512 @ d=4096` | `2439.35 ± 14.83` | `2442.11 ± 13.12` | +0.11% (neutral) |

### Additional quantizations (`Q4_0` and `Q8_0`, default `auto` + `BOOTUP_DEFAULT`, `f16` KV)

Measured back-to-back on `qwen2.5-3b-instruct` requantized locally from `Q4_K_M` with `llama-quantize --allow-requantize` to `Q4_0` (1.86 GiB) and `Q8_0` (3.36 GiB) under default `auto` + `BOOTUP_DEFAULT` (`pp_dpm_mclk` state 3, 1000 MHz under load). Because these files are requantized from `Q4_K_M`, exact per-tensor quant types (such as `output.weight` staying `q6_K` in `Q4_0`) may not match official `Q4_0`/`Q8_0` GGUFs, though the stock vs. patched speed comparison on the same files still holds:

| Quant | Test | Stock `efa8709` (t/s) | Patched (t/s) | Delta |
| --- | --- | ---: | ---: | ---: |
| `Q4_0` | `tg128 @ d=0` | `176.24 ± 0.17` | `186.81 ± 0.19` | +6.00% (+10.57 t/s) |
| `Q4_0` | `tg128 @ d=4096` | `163.91 ± 0.58` | `173.19 ± 0.52` | +5.66% (+9.28 t/s) |
| `Q4_0` | `pp512 @ d=0` | `4404.50 ± 28.20` | `4407.40 ± 31.16` | +0.07% (neutral) |
| `Q4_0` | `pp512 @ d=4096` | `2798.77 ± 11.00` | `2786.33 ± 4.82` | -0.44% (neutral) |
| `Q8_0` | `tg128 @ d=0` | `118.90 ± 0.05` | `121.04 ± 0.07` | +1.80% (+2.14 t/s) |
| `Q8_0` | `tg128 @ d=4096` | `112.99 ± 0.18` | `115.13 ± 0.18` | +1.89% (+2.14 t/s) |
| `Q8_0` | `pp512 @ d=0` | `3339.43 ± 14.49` | `3334.52 ± 18.48` | -0.15% (neutral) |
| `Q8_0` | `pp512 @ d=4096` | `2311.26 ± 25.89` | `2307.06 ± 23.08` | -0.18% (neutral) |

`Q4_0` benefits from both heuristics (+6.00% at `d=0`, +5.66% at `d=4096`). Stock `ggml-vulkan` already uses float dequant for `Q8_0` on non-GCN AMD GPUs (`ggml_vk_should_use_mmvq` in `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `case GGML_TYPE_Q8_0: return device->architecture == vk_device_architecture::AMD_GCN;`), so the `Q8_0` gain (+1.80% at `d=0`, +1.89% at `d=4096`) comes solely from `DMMV_WG_SIZE_LARGE` on `m <= 4096 && k >= 4096`.

## Per-op GPU timing profile (`GGML_VK_PERF_LOGGER=1`, `f16` KV `d=0`, steady-state median of tokens 16 to 64)

| Op | Calls | Stock (us) | Patched (us) | Delta (us) | Delta (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `MUL_MAT_VEC q4_K m=11008 k=2048` (`gate`/`up`) | 72 | 2,202.0 | 2,093.7 | -108.3 | -4.9% |
| `MUL_MAT_ADD q6_K m=2048 k=11008` (`down`) | 18 | 819.8 | 742.1 | -77.7 | -9.5% |
| `MUL_MAT_ADD q4_K m=2048 k=11008` (`down`) | 18 | 610.6 | 548.8 | -61.8 | -10.1% |
| `MUL_MAT_ADD q4_K m=2048 k=2048` (`Q`/`O`) | 71 | 577.1 | 426.7 | -150.4 | -26.1% |
| `MUL_MAT_VEC q6_K m=151936 k=2048` (`lm_head`) | 1 | 515.9 | 515.8 | -0.1 | -0.0% |
| `RMS_NORM_MUL` (`2048`) | 73 | 254.0 | 353.5 | +99.5 | +39.2% |
| `FLASH_ATTN_EXT` (`hsk=128, 16Q/2KV`) | 36 | 224.4 | 253.7 | +29.3 | +13.1% |
| `MUL_MAT_ADD q4_K m=256 k=2048` (`K`/`V`) | 54 | 115.4 | 122.7 | +7.2 | +6.3% |
| `GLU` | 36 | 103.2 | 60.6 | -42.6 | -41.3% |
| `ROPE` | 36 | 88.6 | 88.0 | -0.6 | -0.7% |
| `ROPE_VIEW_SET_ROWS` | 36 | 83.1 | 82.5 | -0.6 | -0.7% |
| `SET_ROWS` | 36 | 82.9 | 82.4 | -0.5 | -0.6% |
| `MUL_MAT_ADD q6_K m=256 k=2048` (`K`/`V`) | 18 | 48.4 | 50.0 | +1.7 | +3.5% |
| `MUL_MAT_VEC q4_K m=2048 k=2048` (layer 0 `Q`) | 1 | 8.2 | 6.0 | -2.2 | -27.3% |
| `GET_ROWS` + `ADD` | 3 | 6.9 | 6.9 | -0.0 | -0.6% |
| Total GPU kernel sum | 509 | 5,742.3 | 5,434.4 | -307.9 | -5.36% |

Note on `RMS_NORM_MUL` / `FLASH_ATTN_EXT` / `GLU`: removing `quantize_q8_1` dispatches shifts command-buffer barrier boundaries relative to surrounding small ops in `GGML_VK_PERF_LOGGER` timestamps; the net GPU kernel sum drops by 307.9 us/tok (-5.36%), matching the clean wall-clock speedup (+5.70%).

## Ablation and rejected levers (`f16` KV, `tg128`)

- `DMMV_WG_SIZE_LARGE` for `m <= 4096 && k >= 1024` alone (without `k >= 4096` guard): regressed `tg128` (`172.29 t/s` vs. `173.72 t/s` stock) because hybrid-reduction barriers hurt short-K `Q`/`O` (`k=2048`) and `K`/`V` (`k=2048`).
- `DMMV_WG_SIZE_LARGE` for `m <= 4096 && k >= 4096` alone: improved `tg128` by +4.0% (`168.93 -> 175.69 t/s` in that run).
- `rm_kq_int = 2` on RDNA 2 MMVQ: small +0.7% gain alone (`174.87 t/s`), but regressed when combined with `DMMV_WG_SIZE_LARGE` (`172.00 t/s`) due to halving workgroup count and raising register pressure.
- Optional cross-vendor shader follow-up (not included in `results/llama-tg128-rdna2.patch`): removing shared-memory `sccache` + per-superblock `barrier()` in `mul_mat_vec_q6_k.comp` and simplifying `smin` from 16 to 4 FMAs + `NUM_COLS == 1` activation hoisting in `mul_mat_vec_q4_k.comp` added another +0.82 t/s at `d=0` (`183.79 -> 184.61 t/s`, `171.36 t/s` at `d=4096`). Kept out of this patch so the change remains strictly RDNA 2-gated.

## Scope and limits

- **Single GPU and model family:** Measured only on one AMD Radeon RX 6800 XT (Mesa RADV) with `Qwen2.5-3B-Instruct` in `Q4_K_M` (`Q4_K` + `Q6_K`), `Q4_0`, and `Q8_0`.
- **Power profile note:** Gains hold similarly under both locked `COMPUTE` (+5.51% to +5.88%) and default `auto` + `BOOTUP_DEFAULT` (+4.96% to +5.29% on `Q4_K_M`, +5.66% to +6.00% on `Q4_0`, +1.80% to +1.89% on `Q8_0`).
- **Affected RDNA 2 quant types:** Although strictly gated to `AMD_RDNA2` (zero effect on RDNA 3/4, GCN, NVIDIA, or Intel), `k < 4096` in `ggml_vk_should_use_mmvq` affects all quantized `n == 1` mat-vecs (and `MUL_MAT_ID`) with `k < 4096` on RDNA 2, and `m <= 4096 && k >= 4096` in `ggml_vk_get_dequantize_mul_mat_vec` affects all types matching that shape on RDNA 2. End-to-end `tg128` speedups are confirmed on `Q4_K_M`, `Q4_0`, and `Q8_0`; end-to-end MoE (`MUL_MAT_ID`) timing has not been measured locally yet.

## Correctness verification

- `git -C build/llama.cpp apply --check "$PWD/results/llama-tg128-rdna2.patch"`: clean pass on `efa8709`.
- Filtered `test-backend-ops test` through `./benchmarks/safe_gpu_run.sh` with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`:
  - 4/4 passed, 0 validation errors on `MUL_MAT` (`q6_K m=16 n=1 k=4096`, `q4_K m=4096 n=1 k=1024`, `q4_K m=1023 n=1 k=4096`, `q5_K m=1023 n=1 k=4096` — exercising both `DMMV_WG_SIZE_LARGE` with non-multiple-of-2 `m` and `DMMV_WG_SIZE_SUBGROUP`).
  - 2/2 passed, 0 validation errors on `MUL_MAT` (`q4_K m=32 n=1 k=256`, `scale_gran=1,2`).
  - 1/1 passed, 0 validation errors on `MUL_MAT` (`q8_0 m=16 n=1 k=4096`).
  - 3/3 passed, 0 validation errors on `MUL_MAT` (`q4_0 m=1000 n=2 k=5120`, `q4_0 m=3000 n=2 k=1024`, `q4_0/bf16 m=256 n=1 k=4096`).
  - 1/1 passed, 0 validation errors on `MUL_MAT_ID` (`q4_K n_mats=16 n_used=4 m=72 n=13 k=2048`).
- Vulkan-validated `llama-bench` (`-fa 1 -ctk f16 -ctv f16 -p 0 -n 32 -r 1` with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`): 0 validation errors on `Q4_K_M`, `Q4_0`, and `Q8_0`.

## Reproduction commands

```bash
# Apply patch cleanly on llama.cpp efa8709 and build llama-bench
git -C build/llama.cpp checkout -- .
git -C build/llama.cpp apply --check "$PWD/results/llama-tg128-rdna2.patch"
git -C build/llama.cpp apply "$PWD/results/llama-tg128-rdna2.patch"
cmake --build build/llama.cpp/build --target llama-bench -j

# Filtered CPU-reference + Vulkan validation check (exercises LARGE and SUBGROUP paths)
./benchmarks/safe_gpu_run.sh --timeout 60 --cooldown 2 -- \
  env VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ./build/llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT \
  -p 'type_a=q4_K,type_b=f32,m=1023,n=1,k=4096|type_a=q5_K,type_b=f32,m=1023,n=1,k=4096|type_a=q6_K,type_b=f32,m=16,n=1,k=4096|type_a=q4_K,type_b=f32,m=4096,n=1,k=1024'

# Clean llama-bench (f16 KV and q8_0 KV, d=0 and d=4096)
./benchmarks/safe_gpu_run.sh --timeout 120 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -ctk f16 -ctv f16 -p 512 -n 128 -d 0,4096 -r 3 --delay 1
./benchmarks/safe_gpu_run.sh --timeout 120 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 0,4096 -r 3 --delay 1

# Requantize locally and benchmark Q4_0 and Q8_0 (f16 KV, d=0 and d=4096)
./build/llama.cpp/build/bin/llama-quantize --allow-requantize \
  build/models/qwen2.5-3b-instruct-q4_k_m.gguf build/models/qwen2.5-3b-instruct-q4_0.gguf Q4_0
./build/llama.cpp/build/bin/llama-quantize --allow-requantize \
  build/models/qwen2.5-3b-instruct-q4_k_m.gguf build/models/qwen2.5-3b-instruct-q8_0.gguf Q8_0
./benchmarks/safe_gpu_run.sh --timeout 180 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench \
  -m build/models/qwen2.5-3b-instruct-q4_0.gguf -m build/models/qwen2.5-3b-instruct-q8_0.gguf \
  -fa 1 -ctk f16 -ctv f16 -p 512 -n 128 -d 0,4096 -r 3 --delay 1
```
