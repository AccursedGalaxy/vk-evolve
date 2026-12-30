# RDNA 3 `Q6_K` coopmat A/B test kit for stock `llama.cpp`

For a new RX 7900 XTX or RX 9070 test, start with [scale prefetch alone on `2a9fb59`](llama-q6k-scale-prefetch.md). The [RX 9070 comparison](llama-rdna4-ab.md) found no repeatable gain from Patch A. Keep the two older patches below as separate controls.

Two standalone `git apply` patches against stock `llama.cpp` commit `efa8709c5421c9c9303aeab8e3a30efa5534c118` targeting the `Q6_K` int8 cooperative-matrix (`mul_mmq_cm1.comp`) performance gap documented in [llama-rdna3-q6k-baseline.md](llama-rdna3-q6k-baseline.md). No external harness or `vk-evolve` CLI is required; all commands below use stock `llama.cpp` binaries (`test-backend-ops` and `llama-bench`).

## Patches

1. Patch A: [llama-rdna3-q6k-loop-prefetch.patch](llama-rdna3-q6k-loop-prefetch.patch) (shader-only, applies to all `KSCALES == 2` coopmat GPUs: `Q6_K`, `Q3_K`, `NVFP4`).
   - In `mul_mmq_cm1.comp` (`#if KSCALES == 2`), hoists `buf_b_d` (`scale_b`) loads out of both the `h` (`K_SUB`) and `r` (`cms_per_row`) loops, cutting `buf_b_d` LDS loads by 4x on Wave32 (`WM=32`, `cms_per_row=2`).
   - Preloads `cache_a[cms_per_row]` and `cache_b[cms_per_col]` per `h` step instead of reloading `cache_b` inside the `r` loop, cutting B `coopMatLoad` calls by 2x (`cms_per_row`) and total `coopMatLoad` calls by 33.3%.
   - In `mul_mmq_cm1_funcs.glsl` (`DATA_A_Q6_K`), replaces `uint ib` in `block_a_prefetch` with `int16_t sc` and `float16_t d` (same 12-byte struct size) and loads both inside `if (loadr == 0)` in `block_a_load`. This overlaps scale/d VRAM fetches with the previous tile's MMA loop, removes all global memory loads from `block_a_to_shmem` before `barrier()`, and reads `data_a_packed16[ib_k].d` once instead of twice.
   - Preserves exact accumulation order (`ks`, `h`, `r`, `c`, `e`) and out-of-bounds zeroing.

2. Patch B: [llama-rdna3-q6k-full-bm128.patch](llama-rdna3-q6k-full-bm128.patch) (Patch A plus `AMD_RDNA3`-only `BM=128`).
   - Includes all changes from Patch A.
   - In `ggml-vulkan.cpp`, sets `l_warptile_mmq_cm1_int_k` to `BM=128, BN=128` strictly when `device->architecture == AMD_RDNA3`, leaving RDNA 4, Intel Arc, NVIDIA, and other architectures at `BM=64, BN=128`.
   - `l_mmq_cm1_wg_denoms_k` and `ggml_vk_matmul_cm1_int_shmem_support` derive directly from `l_warptile_mmq_cm1_int_k`.
   - Shared memory budget at `BM=128, BN=128` on RDNA 3 (64 KiB LDS limit):
     - Dense `MUL_MAT` (`BK_STEP=4`, `QPITCH=36`): 43,008 B (42.0 KiB) for `Q6_K` and `Q3_K`; 44,048 B (43.02 KiB) for `NVFP4` without `ocp_fp4`. For comparison, `Q4_K` and `Q5_K` already use `BM=128, BN=128` at 45,056 B (44.0 KiB).
     - `MUL_MAT_ID` (`BK_STEP=2`, `QPITCH=20`): 24,064 B (23.5 KiB) for `Q6_K` and `Q3_K`; 25,104 B (24.52 KiB) for `NVFP4`.
   - Workgroup size moves from `cm1_bs(64, 128) = 256` to `cm1_bs(128, 128) = 512` (16 Wave32 warps, matching `l_warptile_mmq_cm1_int`), keeping `WM=32, WN=32`, `A_LOADS=1`, and `B_LOADS=1` per thread while doubling B-tile reuse per workgroup.

## Static verification

Local verification was performed on an RX 6800 XT host (RDNA 2, no `VK_KHR_cooperative_matrix`). Local checks cover `git apply --check`, `glslc` compilation (matching `vulkan-shaders-gen.cpp` flags: `-fshader-stage=compute --target-env=vulkan1.2`, no `-O`), `spirv-val --target-env vulkan1.2`, specialization for both `BM=64` and `BM=128` (`DEVICE_ARCH=4`, Wave32, `USE_MAGIC_BIAS=0`), and `spirv-dis` instruction counts. No runtime speedup is claimed here; runtime verification requires an RX 7900 XTX run.

Toolchain versions: `glslc` 2026.4 (1.4.363.0), `spirv-val` / `spirv-opt` / `spirv-dis` v2026.4.

All 6 shader variants (`DATA_A_Q6_K`, `DATA_A_Q3_K`, `DATA_A_NVFP4` across dense `MUL_MAT` and `MUL_MAT_ID` with `MUL_MAT_ID_USE_SUBGROUPS`) passed `glslc` and `spirv-val` with 0 errors in raw form, `BM=64` specialized form, and `BM=128` specialized form. Both patches passed `git apply --check` on clean `efa8709`.

Unrolled SPIR-V instruction counts (`DEVICE_ARCH=4`, Wave32, `WM=32`, `WN=32`, `USE_MAGIC_BIAS=0`; Patch B uses the same shader SPIR-V as Patch A with `BM=128, BLOCK_SIZE=512` specialization):

| Variant | `spirv-val` (raw / BM64 / BM128) | `OpCooperativeMatrixLoadKHR` (stock -> patched) | Workgroup `OpLoad` (stock -> patched) | Per-K-iter StorageBuffer `OpLoad` (stock -> patched) | Blocking StorageBuffer `OpLoad` before `barrier()` (stock -> patched) |
|---|---|---:|---:|---:|---:|
| `q6_k` dense | PASS / PASS / PASS | 48 -> 32 (-33.3%) | 160 -> 136 (-15.0%) | 52 -> 48 (-7.7%) | 12 -> 0 |
| `q6_k` `MUL_MAT_ID` | PASS / PASS / PASS | 24 -> 16 (-33.3%) | 83 -> 71 (-14.5%) | 26 -> 24 (-7.7%) | 6 -> 0 |
| `q3_k` dense | PASS / PASS / PASS | 48 -> 32 (-33.3%) | 160 -> 136 (-15.0%) | 52 -> 52 (0%) | 16 -> 16 |
| `q3_k` `MUL_MAT_ID` | PASS / PASS / PASS | 24 -> 16 (-33.3%) | 83 -> 71 (-14.5%) | 26 -> 26 (0%) | 8 -> 8 |
| `nvfp4` dense | PASS / PASS / PASS | 48 -> 32 (-33.3%) | 200 -> 176 (-12.0%) | 32 -> 32 (0%) | 0 -> 0 |
| `nvfp4` `MUL_MAT_ID` | PASS / PASS / PASS | 24 -> 16 (-33.3%) | 103 -> 91 (-11.7%) | 16 -> 16 (0%) | 0 -> 0 |

Note on `q6_k` StorageBuffer loads: the unrolled SPIR-V module contains two `PREFETCH_BLOCK` expansions (prologue plus loop body) and one `STORE_BLOCK_TO_LDS` expansion (loop body). Stock issues 40 StorageBuffer loads in `PREFETCH_BLOCK` and 12 in `STORE_BLOCK_TO_LDS` (52 per K-loop iteration, 92 static ops in the module). Patch A moves `scales` and single-read `d` into `PREFETCH_BLOCK`, issuing 48 StorageBuffer loads per K-loop iteration (96 static ops across prologue plus loop) with 0 global loads in `STORE_BLOCK_TO_LDS`.

## Stock `llama.cpp` A/B commands (for RX 7900 XTX)

Start from stock `llama.cpp` at `efa8709c5421c9c9303aeab8e3a30efa5534c118` (replace `Vulkan1` with your RX 7900 XTX device index if different).

### 1. Build stock baseline

```sh
git checkout efa8709c5421c9c9303aeab8e3a30efa5534c118
cmake -B build-stock -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-stock -j --target test-backend-ops llama-bench
```

### 2. Apply Patch A or Patch B and build

For Patch A (loop + prefetch only):

```sh
git apply /path/to/llama-rdna3-q6k-loop-prefetch.patch
cmake -B build-patchA -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-patchA -j --target test-backend-ops llama-bench
git checkout -- .
```

For Patch B (loop + prefetch + `AMD_RDNA3` `BM=128`):

```sh
git apply /path/to/llama-rdna3-q6k-full-bm128.patch
cmake -B build-patchB -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-patchB -j --target test-backend-ops llama-bench
git checkout -- .
```

### 3. Correctness checks (`test-backend-ops test`)

Run on each build (`build-stock`, `build-patchA`, `build-patchB`):

```sh
./build-patchB/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT -p 'type_a=q6_K'
./build-patchB/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT_ID -p 'type_a=q6_K'
```

Optionally also check the other `KSCALES == 2` types touched by the loop refactor:

```sh
./build-patchB/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT -p 'type_a=(q3_K|nvfp4)'
./build-patchB/bin/test-backend-ops test -b Vulkan1 -o MUL_MAT_ID -p 'type_a=(q3_K|nvfp4)'
```

Shape coverage note: stock `test-backend-ops perf` includes `m=4096, n=512, k=14336, bs=[1,1]` for all weight types including `q6_K`, whereas stock `test-backend-ops test` does not include `m=4096, n=512, k=14336` (its `q6_K` `MUL_MAT` cases cover `m=16, n=1..9, k=256`, `m=16, n=1/8, k=4096`, and `m=1, n=64, k=256`, plus `MUL_MAT_ID` at `m=64, n=16, k=768`). Running `llama-bench` or a `llama-cli` prompt check on a real `Q6_K` GGUF provides additional end-to-end verification at `m >= 128, n >= 128`.

### 4. Isolated `MUL_MAT` timing (`test-backend-ops perf`)

Run 3 uninstrumented repetitions per build and take the median:

```sh
for b in build-stock build-patchA build-patchB; do
  echo "=== $b ==="
  for run in 1 2 3; do
    ./$b/bin/test-backend-ops perf -b Vulkan1 -o MUL_MAT \
      -p 'type_a=q6_K,type_b=f32,m=4096,n=512,k=14336,bs=\[1,1\]'
  done
done
```

Full 4-format control comparison matching the baseline table:

```sh
./build-patchB/bin/test-backend-ops perf -b Vulkan1 -o MUL_MAT \
  -p 'type_a=(q8_0|q4_K|q5_K|q6_K),type_b=f32,m=4096,n=512,k=14336,bs=\[1,1\]'
```

### 5. End-to-end `llama-bench`

```sh
for b in build-stock build-patchA build-patchB; do
  echo "=== $b ==="
  ./$b/bin/llama-bench -m /path/to/model-Q6_K.gguf \
    -dev Vulkan1 -fa on -ctk f16 -ctv f16 \
    -p 512,2048 -n 128 -b 2048 -ub 512 -r 3
done
```
