---
title: "AMD RDNA 3 Vulkan Q6_K and bf16 bottlenecks"
description: "Root-cause audit of AMD RX 7900 XTX Vulkan bf16 MUL_MAT slowdowns vs. ROCm WMMA and a 3-minute stock llama.cpp A/B test kit for RDNA 3 Q6_K mul_mmq_cm1.comp cooperative-matrix kernels."
target_repo: "ggml-org/llama.cpp"
backend: "ggml-vulkan"
gpus: ["AMD RX 7900 XTX", "AMD RX 7900 XT", "AMD RX 7800 XT", "AMD RX 7700 XT", "AMD RX 7600", "RDNA 3", "gfx1100"]
driver: "Mesa RADV"
ops: ["MUL_MAT", "FLASH_ATTN_EXT"]
quants: ["Q6_K", "Q8_0", "BF16"]
status: "needs-hardware-test"
---

# Vulkan `Q6_K`, `bf16`, and cooperative matrix bottlenecks on AMD RDNA 3

AMD RDNA 3 GPUs (`gfx1100` to `gfx1103`, including RX 7900 XTX, RX 7900 XT, RX 7800 XT, and RX 7600) support `VK_KHR_cooperative_matrix` on Mesa RADV and often match or beat ROCm on single-token decode (`tg128`). On prompt processing (`pp`) with specific tensor types, however, Vulkan can trail ROCm WMMA sharply.

## 1. Confirmed `bf16` `MUL_MAT` 4.6x to 5.8x gap vs. ROCm WMMA

In a third-party RX 7900 XTX (Mesa RADV 25.2.8) profiling dataset from `ggml-org/llama.cpp#34180`, Vulkan `bf16` `MUL_MAT` ran 4.6x to 5.8x slower than ROCm WMMA and accounted for 49.4% to 52.8% of total logged Vulkan `MUL_MAT` time inside `Q6_K` and `Q8_0` models (primarily on `bf16` output/unquantized projections).

Why this happens and what to test:
- **Driver opt-in (Mesa 26.1+):** RADV disables `VK_KHR_shader_bfloat16` by default on GFX11 (RDNA 3) due to hardware BF16 precision quirks (default-on is GFX12 / RDNA 4+). On Mesa 26.1+, run with `RADV_EXPERIMENTAL=bfloat16` (deprecated alias `RADV_PERFTEST=bfloat16` on Mesa 26.1–26.2, removed in 26.3) and a `llama.cpp` build with `GL_EXT_bfloat16` `glslc` support to opt in to `bf16` cooperative matrix (`bf16: 1` in `ggml_vulkan` startup logs).
- **Portable scalar fallback (Mesa 25.x / non-coopmat GPUs):** [results/llama-bf16-scalar.patch](../../results/llama-bf16-scalar.patch) widens the scalar `bf16` shader to `BK=32, BK_STEP=4, FLOAT_TYPEV4`, re-enables `glslc -O`, and adds a direct `matmul_bf16_f32` path (measured 1.13x to 1.40x faster on large-K shapes on RX 6800 XT; see [results/llama-bf16-scalar.md](../../results/llama-bf16-scalar.md)).

Full breakdown and per-op tables: [results/llama-rdna3-bf16-audit.md](../../results/llama-rdna3-bf16-audit.md).

## 2. `Q6_K` cooperative-matrix A/B test kit (awaiting RX 7900 XTX run)

On RDNA 3, `Q6_K` runs through `mul_mmq_cm1.comp` with `KSCALES == 2`. We prepared two standalone patches against stock `llama.cpp` commit `efa8709` to isolate loop-prefetch overhead from `BM=128` tiling:

- Patch A ([llama-rdna3-q6k-loop-prefetch.patch](../../results/llama-rdna3-q6k-loop-prefetch.patch)): reduces `KSCALES == 2` loop and prefetch overhead in `mul_mmq_cm1.comp`.
- Patch B ([llama-rdna3-q6k-full-bm128.patch](../../results/llama-rdna3-q6k-full-bm128.patch)): adds an `AMD_RDNA3`-only `BM=128` tile configuration on top of the loop changes.

Both patches are statically verified with `glslc` and `spirv-val` (0 errors across all 6 affected shader variants). No runtime speedup is claimed until measured on real RDNA 3 hardware.

Full kit instructions and baseline notes:
- [results/llama-rdna3-q6k-ab-kit.md](../../results/llama-rdna3-q6k-ab-kit.md)
- [results/llama-rdna3-q6k-baseline.md](../../results/llama-rdna3-q6k-baseline.md)

## 3. Run the 3-minute stock `llama.cpp` A/B check on your RDNA 3 GPU

You do not need `vk-evolve` installed. On stock `llama.cpp` at `efa8709`:

```bash
# 1. Measure stock baseline on a Q6_K model
./build/bin/llama-bench -m <your-q6_k-model>.gguf -fa 1 -p 512,2048 -n 128 -r 3 --delay 1

# 2. Apply Patch A (or reset and apply Patch B)
curl -sLO https://raw.githubusercontent.com/AccursedGalaxy/vk-evolve/main/results/llama-rdna3-q6k-loop-prefetch.patch
git apply --check llama-rdna3-q6k-loop-prefetch.patch && git apply llama-rdna3-q6k-loop-prefetch.patch
cmake --build build --target llama-bench test-backend-ops -j

# 3. Verify correctness with validation layers
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  ./build/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT -p 'type_a=q6_K,m=128,n=256,k=4096'

# 4. Re-run the exact same llama-bench command
./build/bin/llama-bench -m <your-q6_k-model>.gguf -fa 1 -p 512,2048 -n 128 -r 3 --delay 1
```

Post your stock vs. Patch A/B numbers (plus Mesa/Vulkan driver version) on [issue #15](https://github.com/AccursedGalaxy/vk-evolve/issues/15) or the [Benchmark Submission form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml).
