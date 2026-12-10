# Isolated `whisper.cpp` decoder patch benchmarks on RX 6800 XT

This report splits the three remaining `ggml-vulkan` changes from `results/whisper-decoder-full.patch` into standalone patches against stock `whisper.cpp` (`45acbba`) and measures each one on its own.

## Environment

- Date: 2026-12-10
- CPU: AMD Ryzen 7 5800X (8c/16t, 32 GB DDR4)
- GPU: AMD Radeon RX 6800 XT (`RADV NAVI21`, `gfx1030`, 16 GB VRAM, Wave32/64, 64 KB LDS, no `VK_KHR_cooperative_matrix`)
- GPU clocks: `power_dpm_force_performance_level=manual`, `pp_power_profile_mode=COMPUTE`, 1000 MHz VRAM (`pp_dpm_mclk` state 3)
- Driver / Vulkan: Mesa `26.2.5-arch1.1` (RADV), Vulkan API `1.4.354`
- Upstream base: `whisper.cpp` `45acbba` (`1.9.6-dev`, `ggml 1.2.0`), built with `-G Ninja -DGGML_VULKAN=1 -DCMAKE_BUILD_TYPE=Release`

## Standalone patches

1. [results/whisper-norm-mul-add.patch](whisper-norm-mul-add.patch): fuses `GGML_OP_NORM + GGML_OP_MUL (+ GGML_OP_ADD)` with 1D broadcast bias support and replaces the shared-memory tree reduction in `norm.comp` with `subgroupAdd` and dynamic 128/256/512 block sizes.
2. [results/whisper-batch-n-mul-mat-add.patch](whisper-batch-n-mul-mat-add.patch): extends `mul_mat_vec` bias and residual fusion (`MUL_MAT_ADD` / `MUL_MAT_ADD_ADD`) from `n=1` to small batches (`ne[1] <= max_cols`, `ne[2]*ne[3] == 1`) with 1D broadcast bias flags.
3. [results/whisper-q50-mmvq-bypass.patch](whisper-q50-mmvq-bypass.patch): disables MMVQ (`mul_mat_vecq`) for `GGML_TYPE_Q5_0` on `AMD_RDNA2` so `Q5_0` mat-vec uses float dequant instead.

All three patches pass `git apply --check` cleanly on stock `45acbba`.

## Isolated `whisper-bench -t 8` results (3-run median, ms)

Each patch was applied alone on top of stock `45acbba` and run through `./benchmarks/safe_gpu_run.sh`.

### `ggml-base.en.bin` (`f16`)

| Patch | Encode (ms) | Decode (ms) | Batchd (ms) | Prompt (ms) | Total (ms) | Delta vs stock (Total) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock (`45acbba`) | 11.63 | 274.98 | 84.10 | 79.11 | 450.59 | - |
| `whisper-norm-mul-add.patch` | 10.82 (-7.0%) | 227.79 (-17.2%) | 73.34 (-12.8%) | 74.45 (-5.9%) | 386.90 | -14.1% |
| `whisper-batch-n-mul-mat-add.patch` | 11.72 (+0.8%) | 275.03 (+0.0%) | 77.58 (-7.8%) | 78.95 (-0.2%) | 443.92 | -1.5% |
| `whisper-q50-mmvq-bypass.patch` | 11.65 (+0.2%) | 273.65 (-0.5%) | 84.18 (+0.1%) | 78.94 (-0.2%) | 448.95 | -0.4% |

### `ggml-large-v3-turbo-q5_0.bin` (`q5_0`)

| Patch | Encode (ms) | Decode (ms) | Batchd (ms) | Prompt (ms) | Total (ms) | Delta vs stock (Total) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock (`45acbba`) | 165.21 | 255.87 | 77.67 | 134.41 | 633.49 | - |
| `whisper-norm-mul-add.patch` | 157.83 (-4.5%) | 223.38 (-12.7%) | 70.75 (-8.9%) | 129.07 (-4.0%) | 580.96 | -8.3% |
| `whisper-batch-n-mul-mat-add.patch` | 164.65 (-0.3%) | 256.48 (+0.2%) | 72.68 (-6.4%) | 134.41 (+0.0%) | 629.11 | -0.7% |
| `whisper-q50-mmvq-bypass.patch` | 164.65 (-0.3%) | 255.90 (+0.0%) | 80.68 (+3.9%) | 134.48 (+0.1%) | 636.77 | +0.5% |

## Isolated `whisper-cli` results (`samples/jfk.wav`, 11s audio, `-t 8`)

Wall-clock timings are 3-run medians without `GGML_VK_PERF_LOGGER`. GPU kernel sums and dispatch counts come from a separate single run with `GGML_VK_PERF_LOGGER=1` across all 32 graphs executed for `jfk.wav`.

### `ggml-base.en.bin` (`f16`)

| Patch | Encode (ms) | Batchd (ms) | Total (ms) | GPU kernel sum (ms) | `NORM*` / `MUL` / `ADD` dispatches |
| --- | ---: | ---: | ---: | ---: | --- |
| Stock (`45acbba`) | 16.76 | 44.97 | 171.64 | 35.83 | 564 / 564 / 2,204 |
| `whisper-norm-mul-add.patch` | 15.69 (-6.4%) | 41.31 (-8.1%) | 165.82 (-3.4%) | 32.68 (-8.8%) | 564 / 0 / 1,640 |
| `whisper-batch-n-mul-mat-add.patch` | 16.82 (+0.4%) | 42.53 (-5.4%) | 167.78 (-2.2%) | 32.90 (-8.2%) | 564 / 564 / 644 |
| `whisper-q50-mmvq-bypass.patch` | 16.63 (-0.8%) | 45.77 (+1.8%) | 173.08 (+0.8%) | 36.07 (+0.7%) | 564 / 564 / 2,204 |

### `ggml-large-v3-turbo-q5_0.bin` (`q5_0`)

| Patch | Encode (ms) | Batchd (ms) | Total (ms) | GPU kernel sum (ms) | `NORM*` / `MUL` / `ADD` dispatches |
| --- | ---: | ---: | ---: | ---: | --- |
| Stock (`45acbba`) | 167.40 | 47.41 | 441.11 | 187.97 | 442 / 442 / 1,862 |
| `whisper-norm-mul-add.patch` | 159.22 (-4.9%) | 42.81 (-9.7%) | 433.21 (-1.8%) | 178.12 (-5.2%) | 442 / 0 / 1,380 |
| `whisper-batch-n-mul-mat-add.patch` | 167.01 (-0.2%) | 45.06 (-5.0%) | 441.74 (+0.1%) | 184.86 (-1.7%) | 442 / 442 / 702 |
| `whisper-q50-mmvq-bypass.patch` | 167.17 (-0.1%) | 48.73 (+2.8%) | 446.50 (+1.2%) | 188.56 (+0.3%) | 442 / 442 / 1,862 |

## Findings and upstream recommendation

1. **Upstream `whisper-norm-mul-add.patch` (via `ggml` / `llama.cpp`).** It is the largest standalone win, cutting `whisper-bench` Decode by 17.2% (`base.en`) and 12.7% (`large-v3-turbo-q5_0`), Batchd by 12.8% and 8.9%, and Encode/Prompt by 4.0% to 7.0%. It removes every standalone `MUL` dispatch and drops 482 to 564 `ADD` dispatches on `jfk.wav`.
2. **Upstream `whisper-batch-n-mul-mat-add.patch` (via `ggml` / `llama.cpp`).** It removes 62% to 71% of `ADD` dispatches during batched decoding, cutting `whisper-bench` Batchd by 7.8% (`base.en`) and 6.4% (`large-v3-turbo-q5_0`) and `whisper-cli` Batchd by 5.4% and 5.0%, with neutral impact on `n=1` Decode, Encode, and Prompt.
3. **Drop `whisper-q50-mmvq-bypass.patch`.** Under locked `COMPUTE` clocks (1000 MHz VRAM), bypassing MMVQ for `Q5_0` on RDNA 2 is neutral on `Decode` (0.0%) and regresses `Batchd` by +3.9% in `whisper-bench` (+2.8% in `whisper-cli`) on `large-v3-turbo-q5_0`. The earlier combined ablation in [results/whisper-decoder-results.md](whisper-decoder-results.md) ran under the default `auto` power profile where VRAM clock drops confounded small deltas; at full memory clocks, `q8_1` activation reuse across the 5 beam columns makes MMVQ faster for `Batchd`.

## Scope and limits

- **Single GPU only:** All measurements come from one AMD Radeon RX 6800 XT on Mesa RADV under locked `COMPUTE` clocks (1000 MHz VRAM). No other AMD, NVIDIA, or Intel GPUs have been tested yet.
- **Cross-vendor code paths:** `whisper-norm-mul-add.patch` rewrites `norm.comp` for every Vulkan vendor (using `subgroupAdd` on AMD, Intel, and NVIDIA, and the shared-memory tree reduction fallback on other devices). `whisper-batch-n-mul-mat-add.patch` enables batch-N `MUL_MAT_ADD` fusion across all Vulkan devices. Neither change has been measured outside the RX 6800 XT yet.
- **End-to-end vs. microbenchmark:** `whisper-bench` isolates the decoder/encoder phases (`-14.1%` / `-8.3%` Total for `norm-mul-add`), while full `whisper-cli` runs on 11s audio (`jfk.wav`) include model load, mel spectrogram, and sampling, so end-to-end `whisper-cli` Total deltas are smaller (`-3.4%` on `base.en`, `-1.8%` on `large-v3-turbo-q5_0` for `norm-mul-add`).

## Correctness verification

For all four configurations (`stock` and each standalone patch):

- `ctest --test-dir build/whisper.cpp/build -R whisper --output-on-failure`: 14/14 tests passed.
- Vulkan validation (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`) on `whisper-cli` with `samples/jfk.wav`: 0 validation errors on both `base.en` and `large-v3-turbo-q5_0` in both greedy (`-bo 1 -bs 1`) and default beam-5 modes.
- Transcript output: byte-for-byte match against stock `45acbba` on `samples/jfk.wav` across both models and decoding modes.

## Reproduction commands

```bash
# Verify patch applies cleanly to stock whisper.cpp 45acbba
git -C build/whisper.cpp checkout --detach 45acbba
git -C build/whisper.cpp apply --check "$PWD/results/whisper-norm-mul-add.patch"
git -C build/whisper.cpp apply --check "$PWD/results/whisper-batch-n-mul-mat-add.patch"
git -C build/whisper.cpp apply --check "$PWD/results/whisper-q50-mmvq-bypass.patch"

# Apply one patch, build, and verify
git -C build/whisper.cpp apply "$PWD/results/whisper-norm-mul-add.patch"
cmake --build build/whisper.cpp/build -j
ctest --test-dir build/whisper.cpp/build -R whisper --output-on-failure

# Vulkan validation (greedy and beam-5)
./benchmarks/safe_gpu_run.sh --timeout 60 --cooldown 1 -- \
  env VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ./build/whisper.cpp/build/bin/whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin \
  -f build/whisper.cpp/samples/jfk.wav -t 8

# Benchmark (3 runs, take median)
./benchmarks/safe_gpu_run.sh --timeout 40 --cooldown 2 -- \
  ./build/whisper.cpp/build/bin/whisper-bench -m models/ggml-base.en.bin -t 8
./benchmarks/safe_gpu_run.sh --timeout 40 --cooldown 2 -- \
  ./build/whisper.cpp/build/bin/whisper-bench -m models/ggml-large-v3-turbo-q5_0.bin -t 8

# Per-op GPU profile
./benchmarks/safe_gpu_run.sh --timeout 40 --cooldown 1 -- \
  env GGML_VK_PERF_LOGGER=1 \
  ./build/whisper.cpp/build/bin/whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin \
  -f build/whisper.cpp/samples/jfk.wav -t 8
```
