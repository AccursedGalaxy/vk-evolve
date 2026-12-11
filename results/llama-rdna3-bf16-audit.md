# RDNA 3 Vulkan `bf16` `MUL_MAT` slowdown audit

## Verdict

All measurements in this audit come from a single third-party RX 7900 XTX (`gfx1100`, Mesa RADV 25.2.8) profiling run published on `ggml-org/llama.cpp#34180`. In that dataset, Vulkan multi-token `bf16` `MUL_MAT` runs 4.6x to 5.8x slower than ROCm `rocBLAS` (`Tensile` WMMA `MI16x16x16x1`). In the `Q6_K` and `Q8_0` GGUFs, unquantized `bf16` tensors account for 49.4% (`485.59 ms` of `982.99 ms`) and 52.8% (`509.34 ms` of `965.39 ms`) of all logged Vulkan multi-token `MUL_MAT` time.

Two conditions explain this gap:

1. Based on the observed throughput (`6.29` to `10.16 TFLOPS` vs `53.32 TFLOPS` on ROCm WMMA) and the `ggml-vulkan.cpp` dispatch paths, `device->coopmat_bf16_support` is inferred to have evaluated to `false` in that run (either because Mesa RADV 25.2.8 did not expose `VK_KHR_shader_bfloat16` cooperative matrix support on GFX11, or because the build lacked `GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT`). All `bf16` matmuls then drop out of cooperative matrix WMMA and into the scalar FP32 fallback shader `matmul_bf16_fp32`.
2. That fallback shader runs with `BK=16`, `BK_STEP=2`, `FLOAT_TYPEV2`, no `spirv-opt` (`-O`), and a `f32 -> bf16 -> fp32` activation round-trip. On `m=260, n=512, k=8192`, the large `BM=128` tile adds 32.3% wasted M-rows and low occupancy (`12` tiles, `split_k=8`).

## Source data and code audited

- Public dataset: RX 7900 XTX (`24 GiB` VRAM), Ryzen 9 7900X, Linux `7.0.0-44-generic`, Mesa RADV `25.2.8` (Vulkan API `1.4.318`), ROCm `10.0.0` (`rocprofv3 1.3.5`), `llama.cpp` `b12969` (`74e7f4465`), reported on `ggml-org/llama.cpp#34180`.
- Model files in dataset: three local `qwen4exp 35B.A3B` GGUFs (`Q4_K_M`, `Q6_K`, `Q8_0`). Note that `Q4_K_M` (`56.38B` params, `42/42` layers) differs in tensor quantization layout from `Q6_K` and `Q8_0` (`55.52B` params, `41/41` layers), which keep `m=260, n=512, k=8192` and `m=8192, n=512, k=256` projections in `bf16`.
- Codebase audited: stock `llama.cpp` commit `efa8709c5421c9c9303aeab8e3a30efa5534c118` (`ggml-vulkan.cpp`, `mul_mm.comp`, `mul_mm_funcs.glsl`, `types.glsl`, `vulkan-shaders-gen.cpp`, `CMakeLists.txt`).

## Measured impact in the RX 7900 XTX dataset

### End-to-end baselines and `bf16` share of Vulkan `MUL_MAT`

| GGUF | `pp512` Vulkan / ROCm (t/s) | `pp2048` Vulkan / ROCm (t/s) | Logged Vulkan `MUL_MAT` (ms) | Logged Vulkan `bf16` `MUL_MAT` (ms) | `bf16` share of `MUL_MAT` | ROCm `BBS_BH` `bf16` GEMM (ms) | Vulkan / ROCm `bf16` ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_K_M` | 2,436.77 / 2,820.41 | 3,118.97 / 3,440.17 | 648.67 | 24.57 | 3.8% | 4.22 | 5.82x |
| `Q6_K` | 736.73 / 1,520.72 | 1,135.08 / 1,667.32 | 982.99 | 485.59 | 49.4% | 104.48 | 4.65x |
| `Q8_0` | 414.38 / 792.63 | 676.71 / 1,176.41 | 965.39 | 509.34 | 52.8% | 110.38 | 4.61x |

ROCm `BBS_BH` sums all traced `Cijk_Alik_Bljk_BBS_BH_*` (`MI16x16x16x1`, `ISA1100`) dispatches (`200` in `Q4_K_M`, `2,090` in `Q6_K` and `Q8_0`), matching the exact multi-token `bf16` `MUL_MAT` operation counts logged by `GGML_VK_PERF_LOGGER=1`. Even when adding ROCm's `convert_unary_cont_vec4` `f32 <-> bf16` cast kernels (`27.92 ms` in `Q6_K`, `28.91 ms` in `Q8_0` across `2,090` calls each), ROCm spends `132.40 ms` (`Q6_K`) and `139.29 ms` (`Q8_0`) against Vulkan's `485.59 ms` and `509.34 ms` (3.67x and 3.66x slower on Vulkan).

### Dominant `bf16` shapes vs. quantized Vulkan and ROCm WMMA

Two shapes generate 90.8% of Vulkan `bf16` `MUL_MAT` time in both `Q6_K` (`440.81 ms`) and `Q8_0` (`462.26 ms`):

| Shape (`n=512`, `790` ops each in `Q6_K`/`Q8_0`) | Vulkan `bf16` in `Q6_K` (us / TFLOPS) | Vulkan `bf16` in `Q8_0` (us / TFLOPS) | Vulkan quantized in `Q4_K_M` (us) | ROCm `BBS_BH` in `Q6_K` (us / TFLOPS) | Vulkan / ROCm (`Q6_K`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `m=260, n=512, k=8192` (`2.181 GFLOP`) | 346.64 / 6.29 | 363.50 / 6.00 | 110.38 (`q4_K`), 130.51 (`q6_K`) | 63.77 mean* | ~5.14x* |
| `m=8192, n=512, k=256` (`2.147 GFLOP`) | 211.35 / 10.16 | 221.64 / 9.69 | 110.90 (`q4_K`) | 40.28 / 53.32 | 5.25x |

\* In the ROCm kernel summary, `MT32x32x32_MI16x16x16x1` groups `890` dispatches (`56.76 ms` total in `Q6_K`, `59.97 ms` in `Q8_0`): the `790` calls of `m=260, n=512, k=8192` plus `100` calls of `m=512, n=512, k=2048`. The combined Vulkan time for those same `890` ops is `291.58 ms` (`327.61 us` mean) in `Q6_K` and `305.88 ms` (`343.68 us` mean) in `Q8_0` (5.14x and 5.10x slower than ROCm).

On the same RX 7900 XTX under Vulkan, `bf16` is also 2.66x to 3.29x slower than `q6_K` (`130.51 us`) and `q4_K` (`110.38 us`) at `m=260, n=512, k=8192`, and 1.91x to 2.00x slower than `q4_K` (`110.90 us`) at `m=8192, n=512, k=256`.

## Question 1: `coopmat_bf16_support` on RADV Mesa 25.2.8 (RDNA 3)

The third-party dataset records `KHR_coopmat` support in the Vulkan device log, but does not include `vulkaninfo` output or the `ggml_vulkan` device-init `bf16` capability flag. That `device->coopmat_bf16_support` evaluated to `false` in this run is inferred from the observed `bf16` throughput (`6.29` to `10.16 TFLOPS`, consistent with scalar FP32 and far below ROCm's `53.32 TFLOPS` WMMA) and the pipeline selection logic in `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (commit `efa8709`).

Enabling `bf16` cooperative matrix requires three gates in sequence:

1. Compile-time `glslc` check: `ggml/src/ggml-vulkan/CMakeLists.txt:116-120` tests `GL_EXT_bfloat16` and defines `GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT`. Without it, `coopmat_bf16_support` is compiled out and `vulkan-shaders-gen.cpp:592-599` only compiles the scalar `bf16` shader.
2. Runtime device extension: `ggml-vulkan.cpp:6067-6070` sets `bfloat16_support = true` only when the driver advertises `VK_KHR_shader_bfloat16` (and `GGML_VK_DISABLE_BFLOAT16` is unset). Lines `6156-6163` and `6207-6211` query `VkPhysicalDeviceShaderBfloat16FeaturesKHR::shaderBFloat16Type`.
3. Matching cooperative-matrix mode: `ggml-vulkan.cpp:5783-5801` sets `device->coopmat_bf16_support = true` only if `bfloat16_support` is true and `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` reports a subgroup-scope `BF16 x BF16 + F32 -> F32` mode matching `(coopmat_m, coopmat_n, coopmat_k)`.

If either gate 1 (build-time `GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT`) or gates 2 and 3 (driver `VK_KHR_shader_bfloat16` and matching `BF16` cooperative-matrix properties on GFX11 in Mesa RADV 25.2.8) is unmet, `device->coopmat_bf16_support` stays `false` and pipeline creation skips `matmul_bf16_cm1` (`ggml-vulkan.cpp:3075-3077`).

Upstream Mesa RADV status confirms why gate 2/3 trips on RDNA 3: `VK_KHR_shader_bfloat16` landed in RADV in Mesa 25.2, but was intentionally disabled by default on GFX11 (RDNA 3) due to hardware BF16 precision limitations (default-on is GFX12 / RDNA 4+). Newer Mesa releases (26.1+) expose an opt-in override, `RADV_EXPERIMENTAL=bfloat16` (with deprecated alias `RADV_PERFTEST=bfloat16` on Mesa 26.1–26.2, removed in 26.3), to enable `bf16` cooperative matrix on GFX11–11.5. Checking `vulkaninfo` for `VK_KHR_shader_bfloat16` and inspecting the `ggml_vulkan` startup device line (`bf16: 0` vs `bf16: 1`) confirms which gate is active on a given host.

Pipeline creation then hits the explicit fallback block at `ggml-vulkan.cpp:3466-3486`:

- Condition: `(device->coopmat2 || device->coopmat_support) && !device->coopmat_bf16_support`.
- Pipelines registered: `matmul_bf16_fp32_data` (scalar `mul_mm.comp` compiled with `fp16=false, coopmat=false, coopmat2=false`) for `{GGML_TYPE_BF16, GGML_TYPE_BF16}` (`ggml-vulkan.cpp:3481`).

## Question 2: Shader behavior on `m=260, n=512, k=8192` and `m=8192, n=512, k=256`

### Tile selection and `ALIGNED=1`

For AMD GPUs with `coopmat_support`, `ggml_vk_amd_large_tile_supported` (`ggml-vulkan.cpp:2099-2124`, called at line `5851`) returns `true` for all types on Mesa RADV, including `GGML_TYPE_BF16`. (Intel gates `GGML_TYPE_BF16` large tiles on `device->coopmat_bf16_support` at lines `5858-5862`; AMD does not.) So `tc_bf16_fb` (`ggml-vulkan.cpp:3472-3476`) registers all three scalar tile sizes:

- Small: `BM=32, BN=32, BK=16`, `align=32`
- Medium: `BM=64, BN=64, BK=16`, `BLOCK_SIZE=128`, `align=64`
- Large: `BM=128, BN=128, BK=16`, `BLOCK_SIZE=128`, `align=128`

The non-`coopmat2` tile selector (`ggml-vulkan.cpp:3530-3542`) picks the large `128x128` tile whenever `m > 64 && n > 64`. Both `m=260, n=512, k=8192` and `m=8192, n=512, k=256` therefore run the `128x128` scalar tile.

Alignment is decided at `ggml-vulkan.cpp:7683-7685`:

```cpp
const bool can_align = !quantize_y && ne01 > 8 && ne11 > 8 && batch_aligned;
const uint32_t kpad = quantize_y ? 0 : ggml_vk_align_size(ne10, align); // align = 128
const bool aligned = can_align && ne10 == kpad;
```

Because `8192 % 128 == 0` and `256 % 128 == 0`, both shapes run `ALIGNED=1`. In `mul_mm_funcs.glsl:55-64` and `676-690`, `ALIGNED=1` uses `LOAD_VEC_A=4` and `LOAD_VEC_B=4` (`u16vec4` vectorized loads converted via `bf16_to_fp32`). `aligned` does not check `M % BM == 0`; partial `M` tiles rely on out-of-bounds buffer reads returning zero and bounds-checked stores.

### `BM=128` tile waste and `split_k` on `m=260, n=512, k=8192`

- `m=260, n=512, k=8192`: `ceil(260 / 128) = 3` M-tiles cover rows `0..127`, `128..255`, and `256..383`. The third M-tile has only `4` valid rows out of `128` (96.9% empty), wasting 124 of 384 rows (32.3%) across the dispatch. With `n_tiles = 512 / 128 = 4`, the base grid has only `3 * 4 = 12` workgroups on a 96-CU RX 7900 XTX. `ggml_vk_guess_split_k` (`ggml-vulkan.cpp:7019-7032`) sees `12 <= 96 / 2` and `k >= 2048`, so it sets `split_k = min(96 / 12, 8) = 8`, launching `96` workgroups (1 workgroup per CU at `BLOCK_SIZE=128`, or 4 Wave32s per CU) plus a `split_k_reduce` pass. Effective throughput drops to 6.29 TFLOPS (`Q6_K`) and 6.00 TFLOPS (`Q8_0`).
- `m=8192, n=512, k=256`: `8192 / 128 = 64` M-tiles (0% tile waste) and `4` N-tiles give `256` workgroups (2.67 waves on 96 CUs) with `split_k = 1` (`k < 2048`). Even with zero tile waste and no reduction pass, throughput reaches only 10.16 TFLOPS (`Q6_K`) and 9.69 TFLOPS (`Q8_0`), 5.25x behind ROCm's `53.32 TFLOPS`.

### Narrow scalar inner loop (`BK=16, BK_STEP=2, FLOAT_TYPEV2`)

In `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp:191-197`, only `DATA_A_F32` and `DATA_A_F16` get the wider scalar path:

```glsl
#if defined(DATA_A_F32) || defined(DATA_A_F16)
#define BK 32
#define BK_STEP 4
#else
layout (constant_id = 3) const uint BK = 16;
#define BK_STEP 2
#endif
```

`DATA_A_BF16` falls into `#else`, and the same `#if defined(DATA_A_F32) || defined(DATA_A_F16)` guard at `mul_mm.comp:390-396` and `450-466` restricts `cache_a` and `cache_b` to `FLOAT_TYPEV2` (`vec2`) instead of `FLOAT_TYPEV4` (`vec4`). Compared to `DATA_A_F32`/`DATA_A_F16`:

- `BK=16` instead of `32` doubles outer-loop iterations and workgroup `barrier()` synchronizations per `K` (`512` barriers for `k=8192` vs `256`).
- `BK_STEP=2` with `vec2` instead of `BK_STEP=4` with `vec4` halves shared-memory load width and inner-loop FMA unrolling per step.

### `f32 -> bf16 -> fp32` activation round-trip

At `ggml-vulkan.cpp:7634`, `src0->type == GGML_TYPE_BF16` sets `f16_type = GGML_TYPE_BF16`. Because no `{GGML_TYPE_BF16, GGML_TYPE_F32}` pipeline is registered, `ggml_vk_mul_mat_b_type` (`ggml-vulkan.cpp:7574-7585`) returns `GGML_TYPE_BF16`, setting `y_needs_reformat = true` (`7647`).

Before launching `matmul_bf16_fp32`, `ggml-vulkan` runs `cpy_f32_bf16` / `contig_cpy_f32_bf16` (`ggml-vulkan.cpp:7728-7730, 7828-7840`, `vulkan-shaders-gen.cpp:910, 921`) to pack `f32` activations into `bf16` in `prealloc_y` (skipping the copy only when `src1` matches `prealloc_y_last_tensor_used`). Inside `matmul_bf16_fp32`, `load_b_to_shmem` (`mul_mm_funcs.glsl:681`) immediately unpacks those `bf16` values back to `fp32` via `bf16_to_fp32` (`types.glsl:1025-1028, 1057-1060`).

### `spirv-opt` (`-O`) disabled for all `bf16` shaders

`ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp:363-369` disables `glslc -O` (`spirv-opt`) for every shader whose name contains `"bf16"` (workaround for `ggml-org/llama.cpp#15344`). That filter also catches `matmul_bf16_fp32`, even though the scalar fallback uses plain `uint16_t` storage and `uintBitsToFloat(u << 16)` without `GL_EXT_bfloat16` or `SPV_KHR_bfloat16`.

## Question 3: Fix levers ranked by impact and feasibility

### 1. Model and user lever (immediate, zero code change)

Quantize `bf16` weight tensors to `Q8_0`, or convert them to `F16` when activation and weight magnitudes stay inside `F16` range, before running Vulkan on RDNA 3 with Mesa 25.2.8. At the operator level across different quantized models and tensors in the dataset, `m=260, n=512, k=8192` runs at `130.51 us` (`q6_K`) and `110.38 us` (`q4_K`) in `Q4_K_M`, versus `346.64` to `363.50 us` (`bf16`) in `Q6_K` and `Q8_0` (2.66x to 3.29x faster on the same GPU and driver). `q8_0` was not measured at `m=260, n=512, k=8192` in this dataset.

Removing the `bf16` fallback does not close `Q8_0`'s full prefill gap by itself. In `rocm-memory-copy-summary.csv`, `MEMORY_COPY_HOST_TO_DEVICE` rises from `3,756` copies (`2,295.89 ms`) in `Q4_K_M` to `19,443` (`3,310.74 ms`) in `Q6_K` and `32,977` (`4,660.16 ms`) in `Q8_0` as auto-fit spills the 55B model out of 24 GiB VRAM into CPU-mapped memory. Isolated `Q8_0` `MUL_MAT` (`m=4096, n=512, k=14336`) is only 9.50% slower on Vulkan than ROCm (`1,167.87 us` vs `1,066.54 us`), far below the 73.8% `pp2048` end-to-end gap (`676.71` vs `1,176.41 t/s`).

### 2. `ggml-vulkan` shader and dispatch levers (medium effort, portable)

#### 2a. Widen and clean up the scalar `DATA_A_BF16` path (safe, preserves full `bf16` dynamic range)

- Include `DATA_A_BF16` in the `BK=32, BK_STEP=4, FLOAT_TYPEV4` branch of `mul_mm.comp:191, 390, 450, 461` (and update `tc_bf16_fb` `BK` from `16` to `32` in `ggml-vulkan.cpp:3472-3476`). This halves barrier count and doubles inner-loop vector width.
- Add a `{GGML_TYPE_BF16, GGML_TYPE_F32}` scalar pipeline (or read `f32` `src1` directly when `src1->type == GGML_TYPE_F32`) to remove the `f32 -> bf16 -> fp32` activation round-trip.
- Re-evaluate `BM=128` vs `BM=64` when `m` is not a multiple of `128` and `m_tiles` is small: on `m=260, n=512`, `BM=64` cuts M-row waste from 32.3% (`124/384`) to 18.8% (`60/320`) and raises base tiles from `12` to `20`.
- Narrow the `spirv-opt` disable rule in `vulkan-shaders-gen.cpp:367` so `-O` stays enabled for the scalar `matmul_bf16_fp32` shader (which does not emit `SPV_KHR_bfloat16`), subject to `glslc` and validation testing.

These four changes are now implemented and verified in [llama-bf16-scalar.patch](llama-bf16-scalar.patch) and [llama-bf16-scalar.md](llama-bf16-scalar.md) against stock `llama.cpp` `efa8709`. On an RX 6800 XT (RDNA 2, Mesa RADV 26.2.5), the patch speeds up large-K `bf16` `MUL_MAT` shapes by **1.13x to 1.40x** (`m=2048, n=128, k=4096`: 1.40x; `m=4096, n=512, k=4096`: 1.34x; `m=260, n=512, k=8192`: 1.13x), stays neutral within noise on `m=8192, n=512, k=256` (0.98x GPU time, 1.03x wall-clock), passes CPU-reference and Vulkan validation checks with 0 errors, and cuts numerical error by orders of magnitude by removing `f32 -> bf16` activation truncation. RDNA 3 runtime measurements are still pending, and scalar FP32 still trails native `53.32 TFLOPS` ROCm WMMA.

#### 2b. Opt-in `bf16 -> f16` cast to reach `coopmat1` WMMA (highest shader-side speedup, numerical risk)

On `coopmat_support && !coopmat_bf16_support` GPUs, converting `bf16` weights and activations to `f16` unlocks `matmul_f16_cm1` (`v_wmma_f32_16x16x16_f16`), which is expected (untested on these shapes) to approach ROCm's measured `53.32 TFLOPS` WMMA throughput.

The tradeoff is dynamic range: `f16` saturates at `65,504` (smallest normal `6.10e-5`) versus `bf16`'s `~3.39e38` (smallest normal `1.18e-38`). Models that keep specific projections in `bf16` often do so because activations or weights exceed `f16` range. Silent `bf16 -> f16` conversion risks `Inf`/`NaN` outputs and should only be exposed behind an explicit opt-in flag or `GGML_PREC` policy, never as an unconditional default.

### 3. Driver lever (highest clean speedup on Mesa 26.1+)

- Mesa RADV intentionally leaves `VK_KHR_shader_bfloat16` disabled by default on GFX11 (RDNA 3) because of hardware BF16 precision quirks, enabling it by default only on GFX12 (RDNA 4+).
- Starting in Mesa 26.1, RADV provides an opt-in environment variable: `RADV_EXPERIMENTAL=bfloat16` (also accepted via the deprecated alias `RADV_PERFTEST=bfloat16` on Mesa 26.1–26.2, removed in 26.3), which exposes `bf16` cooperative matrix support on GFX11–11.5. Combined with a `llama.cpp` build compiled with `GGML_VULKAN_BFLOAT16_GLSLC_SUPPORT`, this activates `matmul_bf16_cm1` (`ggml-vulkan.cpp:3075-3077`) with full `bf16` dynamic range.
- Verify on the target RDNA 3 host with `RADV_EXPERIMENTAL=bfloat16 vulkaninfo | grep bfloat16` and confirm `bf16: 1` in the `ggml_vulkan` startup device line. On Mesa 25.x (where `RADV_EXPERIMENTAL=bfloat16` is unavailable), levers 1 and 2 remain the actionable paths.
