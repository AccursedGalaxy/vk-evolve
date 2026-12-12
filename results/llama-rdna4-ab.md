# `llama.cpp` Vulkan patches on RDNA 4 (RX 9070): correctness and A/B

The patches in `results/` were measured on an RX 6800 XT (RDNA 2). This report applies five of them to stock `efa8709` and runs them on an RX 9070 (RDNA 4) to see whether they are safe and whether they help there.

**Summary:** all five pass `test-backend-ops` (`FLASH_ATTN_EXT` and `MUL_MAT`) against the CPU backend with no failures. Not every patch reaches code that RX 9070 runs (see the next section); where they do, none changes end-to-end `llama-bench` throughput beyond run-to-run noise: nearly all deltas are within ±2%. Two outliers in 3-repeat runs disappeared when rerun with 10 repeats; the one remaining (`flash-attn-rdna2`, `pp512@d4096` +5.6%) has a spread of that size and was not rerun.

## Environment

- GPU: AMD Radeon RX 9070 (`RADV GFX1201`, RDNA 4, 16 GB, Wave32/64, 64 KB LDS, `VK_KHR_cooperative_matrix`)
- CPU: AMD Ryzen 9 5900X (12c/24t), 64 GB DDR4
- Driver / Vulkan: Mesa `26.2.4` (RADV), Vulkan API `1.4.354`, Linux 7.0
- GPU clocks: `auto` / `BOOTUP_DEFAULT` (not locked to `COMPUTE`)
- `llama.cpp`: stock `efa8709`, and `efa8709` + each patch, Vulkan backend, Release
- Dates: 2026-12-11 (ReBAR off, 256 MiB BAR) and 2026-12-12 (ReBAR on); see the ReBAR note below
- Not tested: `llama-tg128-rdna2.patch` (gated to `AMD_RDNA2` only) and `rdna3-q6k-full-bm128` (RDNA 3 only)

## Which patched code RX 9070 reaches

RDNA 4 with `VK_KHR_cooperative_matrix` takes different paths from RDNA 2, so not every patch runs on it. From reading the `efa8709` sources (not instrumented at runtime):

- **`flash-attn-rdna2`:** the new Wave32 tuning sits in `get_fa_tuning_params_scalar` for `n_rows >= 64`. On RX 9070, `get_fa_tuning_params` picks `FA_COOPMAT1` for those (`coopmat1_fa_support`), so the tuning is not used for prefill. Decode (`n_rows == 1`) does use the scalar shader, and the shader's `exp2` rewrite (`USE_EXP2 = !LOGIT_SOFTCAP`) is active there; the `Q_IN_REGS` parts are not.
- **`prefill-rdna2`:** the large-tile change only touches the non-coopmat branch, so the RX 9070 tiles are unchanged. The `mul_mmq.comp` indexing change is reached for dense `Q4_K` and `Q5_K`, because RDNA 4 skips the `cm1` integer pipelines for those types (`if (!rdna4)`) and stays on `mul_mmq.comp`. Dense `Q6_K` uses `mul_mmq_cm1` and is not affected.
- **`moe-rdna2`:** on RDNA 4 every quantized `MUL_MAT_ID` type has a `matmul_id_subgroup_*_cm1` pipeline, and the `128x64` tile is gated to `AMD_RDNA2`, so the MoE part of the patch does not run here. Its `mul_mmq.comp` and `BK_STEP` changes do reach dense `Q4_K`/`Q5_K`. Its A/B is therefore a no-regression check, which also fits the 3-repeat `-11.9%` outlier being noise.
- **`bf16-scalar`:** only changes the BF16 matmul path. The benchmark model is `Q4_K_M` with no BF16 weights, so this A/B does not exercise the patch; only `test-backend-ops -o MUL_MAT` (which includes BF16 cases) does. A BF16-model A/B is not included.
- **`rdna3-q6k-loop-prefetch`:** targets `mul_mmq_cm1` for `Q6_K`, which RDNA 4 does use for dense `Q6_K`, so this A/B (14B `Q6_K` model) exercises it, with no measurable change.

## Correctness

```sh
test-backend-ops -b Vulkan0 -o FLASH_ATTN_EXT
test-backend-ops -b Vulkan0 -o MUL_MAT
```

| Patch | `FLASH_ATTN_EXT` | `MUL_MAT` |
| --- | ---: | ---: |
| `flash-attn-rdna2` | 6050/6050 passed | 2934/2934 passed |
| `prefill-rdna2` | 6050/6050 passed | 2934/2934 passed |
| `moe-rdna2` | 6050/6050 passed | 2934/2934 passed |
| `bf16-scalar` | 6050/6050 passed | 2934/2934 passed |
| `rdna3-q6k-loop-prefetch` | 6050/6050 passed | 2934/2934 passed |

## Stock baseline (`Qwen2.5-3B-Instruct-Q4_K_M`, 10 repeats, ReBAR on)

```sh
vk-evolve bench --llama-bench <stock>/llama-bench --model qwen2.5-3b-instruct-q4_k_m.gguf --gpu 0 --reps 10
```

| Test | t/s |
| --- | ---: |
| `pp512` | 7429.18 ± 144.15 |
| `pp2048` | 7081.51 ± 6.36 |
| `tg128` | 190.81 ± 0.95 |
| `pp512@d4096` | 5633.96 ± 130.28 |
| `pp2048@d4096` | 5740.38 ± 6.79 |
| `tg128@d4096` | 181.33 ± 0.77 |

The matching leaderboard entry is `results/leaderboard/amd-rx-9070-radv-llama.json` (submitted separately).

## A/B per patch

```sh
vk-evolve bench --llama-bench <stock>/llama-bench --compare <patched>/llama-bench --model <model> --gpu 0 [--reps 10]
```

Each patch was run against stock back to back in the same session, on the workload its RDNA 2 report used: Qwen2.5-3B Q4_K_M for the dense patches, `OLMoE-1B-7B-0125-Instruct-Q4_K_M` for `moe-rdna2`, and a 14B `Q6_K` model (qwen2 architecture) for the `Q6_K` loop patch.

### `flash-attn-rdna2` ([llama-flash-attn-rdna2.patch](llama-flash-attn-rdna2.patch))

Model: `qwen2 3B Q4_K - Medium`, 3 repeats, ReBAR off.

| Test | Stock (t/s) | Patched (t/s) | Delta |
| --- | ---: | ---: | ---: |
| `pp512` | 7515.01 ± 129.64 | 7583.67 ± 189.21 | +0.91% |
| `pp2048` | 7111.24 ± 9.00 | 7080.60 ± 8.55 | -0.43% |
| `tg128` | 189.71 ± 0.22 | 189.60 ± 1.09 | -0.06% |
| `pp512@d4096` | 5297.37 ± 117.65 | 5596.08 ± 269.04 | +5.64% |
| `pp2048@d4096` | 5746.33 ± 9.47 | 5710.68 ± 42.45 | -0.62% |
| `tg128@d4096` | 180.83 ± 0.77 | 180.14 ± 0.77 | -0.38% |

### `prefill-rdna2` ([llama-prefill-rdna2.patch](llama-prefill-rdna2.patch))

Model: `qwen2 3B Q4_K - Medium`, 3 repeats, ReBAR off.

| Test | Stock (t/s) | Patched (t/s) | Delta |
| --- | ---: | ---: | ---: |
| `pp512` | 7362.68 ± 135.63 | 7518.78 ± 196.77 | +2.12% |
| `pp2048` | 7060.21 ± 9.64 | 6988.50 ± 122.87 | -1.02% |
| `tg128` | 188.79 ± 1.18 | 188.71 ± 1.30 | -0.04% |
| `pp512@d4096` | 5610.06 ± 285.67 | 5549.61 ± 266.87 | -1.08% |
| `pp2048@d4096` | 5690.08 ± 58.73 | 5715.67 ± 12.14 | +0.45% |
| `tg128@d4096` | 179.08 ± 0.75 | 178.46 ± 0.22 | -0.35% |

### `moe-rdna2` ([llama-moe-rdna2.patch](llama-moe-rdna2.patch))

Model: `olmoe A1.7B Q4_K - Medium`, 10 repeats, ReBAR on.

| Test | Stock (t/s) | Patched (t/s) | Delta |
| --- | ---: | ---: | ---: |
| `pp512` | 11812.22 ± 374.21 | 11811.25 ± 380.57 | -0.01% |
| `pp2048` | 11335.23 ± 33.36 | 11321.59 ± 41.72 | -0.12% |
| `tg128` | 410.74 ± 3.16 | 411.58 ± 2.57 | +0.21% |
| `pp512@d4096` | 9702.46 ± 691.05 | 9609.73 ± 721.45 | -0.96% |
| `pp2048@d4096` | 10341.16 ± 25.47 | 10325.23 ± 32.80 | -0.15% |
| `tg128@d4096` | 299.06 ± 0.56 | 297.82 ± 3.02 | -0.41% |

### `bf16-scalar` ([llama-bf16-scalar.patch](llama-bf16-scalar.patch))

Model: `qwen2 3B Q4_K - Medium`, 10 repeats, ReBAR on.

| Test | Stock (t/s) | Patched (t/s) | Delta |
| --- | ---: | ---: | ---: |
| `pp512` | 7417.95 ± 141.91 | 7399.60 ± 109.54 | -0.25% |
| `pp2048` | 7082.14 ± 7.25 | 7083.02 ± 8.17 | +0.01% |
| `tg128` | 190.92 ± 0.86 | 191.33 ± 0.41 | +0.21% |
| `pp512@d4096` | 5560.25 ± 232.94 | 5647.46 ± 116.68 | +1.57% |
| `pp2048@d4096` | 5731.42 ± 12.68 | 5748.19 ± 15.14 | +0.29% |
| `tg128@d4096` | 180.88 ± 0.89 | 181.28 ± 0.78 | +0.22% |

### `rdna3-q6k-loop-prefetch` ([llama-rdna3-q6k-loop-prefetch.patch](llama-rdna3-q6k-loop-prefetch.patch))

Model: `qwen2 14B Q6_K`, 3 repeats, ReBAR off.

| Test | Stock (t/s) | Patched (t/s) | Delta |
| --- | ---: | ---: | ---: |
| `pp512` | 1510.31 ± 1.44 | 1507.03 ± 0.48 | -0.22% |
| `pp2048` | 1484.60 ± 1.71 | 1479.50 ± 1.55 | -0.34% |
| `tg128` | 47.75 ± 0.04 | 47.73 ± 0.07 | -0.04% |
| `pp512@d4096` | 1383.92 ± 10.12 | 1377.71 ± 11.37 | -0.45% |
| `pp2048@d4096` | 1348.28 ± 6.13 | 1344.58 ± 2.85 | -0.27% |
| `tg128@d4096` | 44.96 ± 0.03 | 44.82 ± 0.06 | -0.32% |

In the first 3-repeat runs, `moe-rdna2` showed -11.9% on `pp512@d4096` and `bf16-scalar` -5.5% on `tg128@d4096`, both with large spread; the 10-repeat reruns above show both are noise.

## ReBAR note

`vk-evolve doctor` warned on 2026-12-11 that the 256 MiB BAR "can cause severe ggml-vulkan slowdowns". On this system it made no measurable difference: the stock Qwen2.5-3B baseline with ReBAR on (above) is within about 1-3% of the ReBAR-off run (`pp512` 7630 vs 7429, `pp2048` 7131 vs 7082, `tg128` 189.5 vs 190.8, `tg128@d4096` 179.5 vs 181.3). A further A/B with `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` on two larger models (a 27B model fully offloaded, and a 32B `Q6_K` with 35 of 64 layers offloaded) was also within 1%. The warning may still apply to other GPUs or workloads; it did not show here.

## Measurement note

Run-to-run spread on this machine was below 1% only with the CPU otherwise idle. With unrelated CPU-heavy jobs running, the same stock binary scattered by 10-20%, so those runs were discarded.
