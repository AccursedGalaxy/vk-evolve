# Whisper decoder optimization results (`ggml-vulkan` and `whisper.cpp`) on RX 6800 XT

## Environment

- Date: 2026-12-09
- Host: `pegasus` (AMD Ryzen 7 5800X, 8c/16t, 32 GB DDR4, kernel `7.2.8-9-omarchy`)
- GPU: AMD Radeon RX 6800 XT (`RADV NAVI21`, `gfx1030`, 64 KB LDS, Wave32/64, no `VK_KHR_cooperative_matrix`)
- Driver / Vulkan: Mesa `26.2.5-arch1.1` (RADV), Vulkan API `1.4.354`, `glslc 2026.4`
- Upstream `whisper.cpp`: `45acbba` (`1.9.6-dev`, `ggml 1.2.0`), built with `-G Ninja -DGGML_VULKAN=1 -DCMAKE_BUILD_TYPE=Release`
- Patches:
  - Combined patch on `45acbba`: `results/whisper-decoder-full.patch`
  - Standalone `whisper.cpp` decoder graph patch: `results/whisper-decoder-graph-scale.patch`

## Optimizations

1. Opt 1: fused `NORM_MUL_ADD` / `NORM_MUL` and `USE_SUBGROUP_ADD` (`norm.comp`, `ggml-vulkan.cpp`, `ggml-vulkan-types.h`, `vulkan-shaders-gen.cpp`).
   - Replaced `norm.comp`'s 9-barrier shared-memory tree reduction with `subgroupAdd` (1 barrier) and dynamic 128/256/512 block-size specialization.
   - Added `GGML_OP_NORM + GGML_OP_MUL + GGML_OP_ADD` (supporting both 1D broadcast bias and full-shape residual) and `GGML_OP_NORM + GGML_OP_MUL` fusion.
   - Collapses each Whisper LayerNorm from 3 dispatches and 2 pipeline barriers to 1 dispatch (`39` to `13` in `large-v3-turbo`, `57` to `19` in `base.en` per decode step).
2. Opt 2: batch-N `MUL_MAT_ADD` / `MUL_MAT_ADD_ADD` fusion with 1D broadcast bias (`mul_mat_vec_base.glsl`, `mul_mat_vec_iface.glsl`, `ggml-vulkan.cpp`, `ggml-vulkan-types.h`).
   - Extended `mul_mat_vec` bias and residual fusion from `ggml_nrows(mul) == 1` to small batches (`ne[1] <= max_cols`, `ne[2]*ne[3] == 1`), adding `MAT_VEC_FUSION_FLAGS_BIAS0_BCAST` and `BIAS1_BCAST` for 1D biases.
   - Removes `ADD` dispatches in Whisper's default `beam_size=5` (`Batchd n=5`) decoder, where `ADD` took 14.4% (`large-v3-turbo`) to 22.0% (`base.en`) of GPU time.
3. Opt 3: RDNA 2 `Q5_0` MMVQ bypass (`ggml-vulkan.cpp`).
   - In `ggml_vk_should_use_mmvq`, return `false` for `GGML_TYPE_Q5_0` on `AMD_RDNA2`. This avoids `quantize_q8_1`, a barrier, and five 16-bit loads per 22-byte block in `mul_mat_vecq`, while keeping MMQ active for large-batch `mul_mm` (Encoder and Prompt).
   - **Update (2026-12-10):** The 1.23x to 1.39x combined headline below includes Opt 3 (measured under the default `auto` power profile). Isolated locked-clock (`COMPUTE`) benchmarks in [results/whisper-decoder-split.md](whisper-decoder-split.md) later showed Opt 3 is neutral on `Decode` (0.0%) and regresses `Batchd` by +3.9%, so Opt 3 is being dropped from upstream plans.
4. Opt 4: remove decoder self-attention `ggml_scale(Q)` and `ggml_scale(K)` under Flash Attention (`src/whisper.cpp`).
   - Matches the encoder path by passing `KQscale * KQscale` (`1.0f / sqrt(d_head)`) directly to `ggml_flash_attn_ext` instead of dispatching two `GGML_OP_SCALE` kernels per decoder layer (`8` per step in `large-v3-turbo`, `12` per step in `base.en`).

## Step-by-step ablation (`whisper-bench -t 8`)

### `ggml-large-v3-turbo-q5_0.bin` (`q5_0`)

| Stage | Encode (ms) | Decode (ms / 256) | Batchd (ms / 320) | Prompt (ms / 4096) | Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 0 Stock (`45acbba`) | 191.84 | 307.88 | 101.72 | 160.51 | 762.58 |
| Phase 2 (Encoder FA RDNA 2) | 162.08 | 298.04 | 99.32 | 154.20 | 713.92 |
| + Opt 1 (`NORM_MUL_ADD` + subgroup) | 154.32 | 263.93 | 91.80 | 149.54 | 659.88 |
| + Opt 2 (Batch-N `MUL_MAT_ADD`) | 154.21 | 260.18 | 84.90 | 147.13 | 646.68 |
| + Opt 3 (RDNA 2 `Q5_0` MMVQ bypass) | 150.66 | 249.59 | 82.56 | 145.22 | 628.29 |
| + Opt 4 (Decoder `Q`/`K` scale in FA, 3-run median) | 150.97 | 243.80 | 80.31 | 145.10 | 620.05 |
| Speedup vs Stock | 1.27x | 1.26x | 1.27x | 1.11x | 1.23x |

### `ggml-base.en.bin` (`f16`)

| Stage | Encode (ms) | Decode (ms / 256) | Batchd (ms / 320) | Prompt (ms / 4096) | Total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phase 0 Stock (`45acbba`) | 18.39 | 329.29 | 105.81 | 113.53 | 567.58 |
| Phase 2 (Encoder FA RDNA 2) | 14.45 | 311.30 | 100.26 | 104.64 | 530.90 |
| + Opt 1 (`NORM_MUL_ADD` + subgroup) | 13.77 | 262.14 | 88.14 | 98.34 | 462.64 |
| + Opt 2 (Batch-N `MUL_MAT_ADD`) | 13.37 | 260.07 | 77.49 | 98.13 | 449.32 |
| + Opt 4 (Decoder `Q`/`K` scale in FA, 3-run median) | 12.84 | 230.61 | 69.84 | 93.81 | 407.43 |
| Speedup vs Stock | 1.43x | 1.43x | 1.52x | 1.21x | 1.39x |

## GPU shader time reduction (`GGML_VK_PERF_LOGGER=1`, `whisper-bench`)

| Model | Phase | Before decoder opts (GPU ms) | After Opt 1 to 4 (GPU ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `large-v3-turbo-q5_0` | Decode `n=1` (768 graphs) | 584.51 ms (`761.1 us/graph`) | 458.24 ms (`596.7 us/graph`) | 1.28x (-21.6%) |
| `large-v3-turbo-q5_0` | Batchd `n=5` (66 graphs) | 79.62 ms (`1206.3 us/graph`) | 62.60 ms (`948.4 us/graph`) | 1.27x (-21.4%) |
| `base.en` (`f16`) | Decode `n=1` (768 graphs) | 552.90 ms (`719.9 us/graph`) | 377.00 ms (`490.9 us/graph`) | 1.47x (-31.8%) |
| `base.en` (`f16`) | Batchd `n=5` (66 graphs) | 73.58 ms (`1114.8 us/graph`) | 45.59 ms (`690.8 us/graph`) | 1.61x (-38.0%) |

## End-to-end `whisper-cli` (`samples/jfk.wav`, 11s audio, `-t 8`, 3-run median)

| Model | Encode (ms) | Batchd (ms) | Total (ms) | Realtime factor |
| --- | ---: | ---: | ---: | ---: |
| `large-v3-turbo-q5_0` | 139.61 | 46.20 (138 runs) | 412.29 (`412.23` to `412.94`) | 26.7x |
| `base.en` (`f16`) | 17.53 | 39.68 (126 runs) | 165.73 (`165.01` to `166.24`) | 66.4x |

## Correctness verification

- Vulkan validation layers (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`): 0 validation errors across greedy (`-bo 1 -bs 1`) and beam-search (default) `whisper-cli` runs on both `large-v3-turbo-q5_0` and `base.en`.
- Transcription output: exact match on `samples/jfk.wav` for both models in greedy and beam-5 modes.
- Unit test suite: `ctest --test-dir build/whisper.cpp/build -R whisper` passed 14/14.

## Reproduction commands

```bash
# Guarded 3-run whisper-bench
./benchmarks/safe_gpu_run.sh --timeout 30 -- ./build/whisper.cpp/build/bin/whisper-bench -m models/ggml-large-v3-turbo-q5_0.bin -t 8
./benchmarks/safe_gpu_run.sh --timeout 30 -- ./build/whisper.cpp/build/bin/whisper-bench -m models/ggml-base.en.bin -t 8

# Vulkan-validated whisper-cli
./benchmarks/safe_gpu_run.sh --timeout 40 -- env VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ./build/whisper.cpp/build/bin/whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin -f build/whisper.cpp/samples/jfk.wav -t 8
```
