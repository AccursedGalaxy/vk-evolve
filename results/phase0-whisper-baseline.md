# Phase 0 Stock Baseline — `whisper.cpp` (`ggml-vulkan`) on RX 6800 XT

## Environment
- **Date:** 2026-12-08
- **Host:** `pegasus` — AMD Ryzen 7 5800X (8c/16t), 32 GB DDR4, kernel `7.2.8-9-omarchy`
- **GPU:** AMD Radeon RX 6800 XT (`RADV NAVI21`, `gfx1030`, 64 KB LDS, Wave32/64, no `VK_KHR_cooperative_matrix`)
- **Driver / Vulkan:** Mesa `26.2.5-arch1.1` (RADV), Vulkan API `1.4.354`, `glslc 2026.4`
- **Upstream `whisper.cpp`:** `45acbba` (`1.9.6-dev`, `ggml 1.2.0`), built with `-G Ninja -DGGML_VULKAN=1 -DCMAKE_BUILD_TYPE=Release`
- **Audio sample:** `samples/jfk.wav` (11s), `-t 8`, flash attention enabled (default)

## End-to-End `whisper-bench` Baseline

| Model | Encode (ms) | Decode (ms / 256) | Batchd (ms / 320) | Prompt (ms / 4096) | Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ggml-base.en.bin` (`f16`) | 18.39 | 329.29 (1.29/run) | 105.81 (0.33/run) | 113.53 (0.03/run) | 567.58 |
| `ggml-large-v3-turbo-q5_0.bin` (`q5_0`) | 191.84 | 307.88 (1.20/run) | 101.72 (0.32/run) | 160.51 (0.04/run) | 762.58 |

## Per-Shader GPU Profile (`GGML_VK_PERF_LOGGER=1`, `whisper-cli` on `jfk.wav`)

### `large-v3-turbo-q5_0` (Total GPU shader time: `215.00 ms`)

| Rank | Shader / Op | Shape | Calls | Total GPU Time | Share | Achieved Throughput |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | **`FLASH_ATTN_EXT`** | `hsk=64, nh=20, Q=1500, KV=1500` (encoder) | 32 | **53.86 ms** | **25.0%** | **6.85 TFLOPS/s** |
| 2 | `MUL_MAT q5_0` | `m=1280, n=1500, k=1280` | 136 | 34.75 ms | 16.2% | 19.08 TFLOPS/s |
| 3 | `MUL_MAT q5_0` | `m=1280, n=1500, k=5120` | 32 | 29.27 ms | 13.6% | 21.49 TFLOPS/s |
| 4 | `MUL_MAT q5_0` | `m=5120, n=1500, k=1280` | 32 | 26.86 ms | 12.5% | 23.42 TFLOPS/s |
| 5 | `ADD` | various (290 encoder + decoder) | 1862 | 24.30 ms | 11.3% | — |
| 6 | `MUL_MAT_VEC q5_0` | `m=1280, n=5, k=1280` (decoder) | 624 | 7.50 ms | 3.5% | 1.61 TFLOPS/s |

### `base.en` (`f16`, Total GPU shader time: `51.92 ms`)
- `FLASH_ATTN_EXT` encoder (`hsk=64, nh=8, Q=1500, KV=1500`): `6.75 ms` (`13.0%` of GPU time, **4.09 TFLOPS/s**).
- `MUL_MAT f16` encoder: `8.3–13.2 TFLOPS/s`.

## RADV Pipeline Stats (`GGML_VK_PIPELINE_STATS=flash_attn`)

Primary encoder attention pipeline (`flash_attn_f32_f16`, from `flash_attn.comp`):
- **SGPRs:** `108`
- **VGPRs:** `96` (0 spills)
- **LDS size:** `28,672` bytes (28 KB)
- **Subgroups per SIMD:** **`4`** (low occupancy)
- **Code size:** `19,648` bytes

## Phase 0 Verdict: #1 Target Shader
**Target:** `flash_attn.comp` (`flash_attn_f32_f16` — non-CoopMat Vulkan Flash Attention).

**Why:**
1. Single largest dispatch bottleneck in `large-v3-turbo-q5_0`: **53.86 ms** (`25.0%` of all GPU shader time, `31.3%` of encoder GPU time).
2. Massive compute headroom: achieves only **6.85 TFLOPS/s** (and **4.09 TFLOPS/s** on `base.en`) on an RX 6800 XT where `MUL_MAT q5_0` already hits **19–23 TFLOPS/s** — a >3x utilization gap, with only **4 subgroups/SIMD** due to 96 VGPRs + 28 KB LDS.
3. High upstream leverage: improving non-CoopMat `flash_attn.comp` directly accelerates both `whisper.cpp` encoder attention and `llama.cpp` prompt/prefill attention across all non-CoopMat Vulkan GPUs (AMD RDNA 2, Intel Arc, mobile/handheld GPUs).
