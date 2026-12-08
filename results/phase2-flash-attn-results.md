# Phase 2 Results — `flash_attn.comp` + RDNA 2 Tuning (`ggml-vulkan`)

## Environment
- **Date:** 2026-12-08
- **Host:** `pegasus` — AMD Ryzen 7 5800X (8c/16t), 32 GB DDR4, kernel `7.2.8-9-omarchy`
- **GPU:** AMD Radeon RX 6800 XT (`RADV NAVI21`, `gfx1030`, 64 KB LDS, Wave32/64, no `VK_KHR_cooperative_matrix`)
- **Driver / Vulkan:** Mesa `26.2.5-arch1.1` (RADV), Vulkan API `1.4.354`, `glslc 2026.4`
- **Upstream `whisper.cpp`:** `45acbba` (`1.9.6-dev`, `ggml 1.2.0`)
- **Patch:** `results/phase2-flash-attn-rdna2.patch`

## Changes
1. **RDNA 2 scalar FA tuning (`ggml-vulkan.cpp`):** For discrete AMD RDNA (`!uma`, Wave32 capable) at `hsk=hsv=64`, `n_rows >= 64`, `f16` K/V, switch from stock Wave64 + 26 KB dummy LDS (`wg=128, br=8, bc=32, d_split=8, row_split=1, sg=64, limit_shmem=1664`) to Wave32 (`wg=64, br=16, bc=32, d_split=4, row_split=2, sg=32, shmem_staging=0, limit_shmem=0`).
2. **Shader optimizations (`flash_attn.comp`):**
   - Hoist `Q` tile into registers (`Q_reg`) outside the `j` loop when `!MMQ && HSK_per_thread/4 <= 4 && rows_per_thread <= 8`, eliminating 128 LDS `Qf` reads per `j` iteration.
   - Pre-scale `Q` (and mask/sink/offset) by `log2(e)` when `!MMQ && !LOGIT_SOFTCAP` and use hardware `exp2()` (`v_exp_f32`) directly, converting `Mf` back to natural log on the `p.k_num > 1` split-K store path.
   - Prefetch `Vf` loads before `exp2()` and use `fma()` in the `P*V` accumulation loop when `!MMQ && HSV_per_thread/4 <= 4`.

## Standalone Harness Ablation (`64x20x1500x1500`, `--warmup 50 --iters 50`)

All candidates verified with `VK_LAYER_KHRONOS_validation` (`val_errors=0`), `non_finite=0`, and full 1.92M-float FP64 CPU reference.

| Variant | Median (us) | Min (us) | Throughput (TFLOPS/s) | Speedup | Max Abs Err | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock shader + stock spec | 1414.48 | 1396.20 | 8.144 | 1.00x | `7.13e-5` | `1.17e-5` |
| Stock shader + RDNA 2 Wave32 spec | 718.52 | 709.36 | 16.033 | 1.97x | `1.05e-4` | `1.57e-5` |
| + Hoisted `Q_reg` | 657.12 | 641.92 | 17.531 | 2.15x | `1.05e-4` | `1.57e-5` |
| + `exp2` (`LOG2E` pre-scale) | 645.88 | 628.96 | 17.836 | 2.19x | `1.11e-4` | `1.57e-5` |
| + `Vf` prefetch + `fma` (final patch) | **640.16** | **617.40** | **17.996** | **2.21x** | `1.08e-4` | `1.57e-5` |

Multi-shape standalone checks (final patch, `--warmup 50 --iters 50`):
- `base.en` (`64x8x1500x1500`): `362.40 us` (`12.715 TFLOPS/s`), `val_errors=0`, `max_abs_err=9.85e-5`.
- Non-aligned KV (`64x20x1500x1499`): `641.88 us` (`17.935 TFLOPS/s`), `val_errors=0`, `max_abs_err=1.04e-4`.

## End-to-End `whisper.cpp` Verification (`jfk.wav`, `-t 8`)

| Model | Metric | Stock | Patched | Delta / Speedup |
| --- | --- | ---: | ---: | ---: |
| `large-v3-turbo-q5_0` | `FLASH_ATTN_EXT` encoder (32x, GPU) | 53.86 ms (6.85 TFLOPS/s) | **29.48 ms (12.51 TFLOPS/s)** | **-24.38 ms (1.83x)** |
| `large-v3-turbo-q5_0` | `whisper-bench` Encode (3-run median) | 191.84 ms | **166.13 ms** (`166.04–166.34`) | **-25.71 ms (1.155x)** |
| `base.en` (`f16`) | `FLASH_ATTN_EXT` encoder (6x, GPU) | 6.75 ms (4.09 TFLOPS/s) | **3.99 ms (6.92 TFLOPS/s)** | **-2.76 ms (1.69x)** |
| `base.en` (`f16`) | `whisper-bench` Encode | 18.39 ms | **15.03 ms** | **-3.36 ms (1.224x)** |

Exact `jfk.wav` transcription verified unchanged on both models.
