# AMD RDNA Flash Attention in `llama.cpp`

[`llama.cpp` merged #34153](https://github.com/ggml-org/llama.cpp/pull/34153) on December 19, 2026 as [`50e24fd`](https://github.com/ggml-org/llama.cpp/commit/50e24fd01401215f3d090d3dc639d6c242d7de1c). The final version also permits eligible AMD APUs, checks shared memory after selecting the Wave32 settings and shares the shader code that loads V.

## Original submission draft

The draft below predates review. Its `f16` numbers differ from the [original report](../results/llama-flash-attn-rdna2.md), which supplies the figures in the README and on the website. Both use `de96f03` as the baseline. At `pp4096`, the draft table shows +12.2% for `f16` and +11.8% for `q8_0`.

Title: `vulkan: optimize scalar flash_attn for discrete AMD RDNA`

## Overview

This PR optimizes the scalar `FLASH_ATTN_EXT` prompt processing path on discrete AMD RDNA GPUs without cooperative matrix support (tested on RX 6800 XT, RDNA 2, Mesa RADV). It speeds up `FLASH_ATTN_EXT` by 1.76x to 2.20x in `test-backend-ops perf` and improves `llama-bench` prompt processing on Qwen2.5-3B Q4_K_M by +12.2% at `pp4096` and +19.1% at `pp8192` for both `f16` and `q8_0` KV caches.

In `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`get_fa_tuning_params_scalar`), discrete non-GCN AMD GPUs with `subgroup_size_control` (`subgroup_min_size <= 32`) now use Wave32 (`subgroup_size = 32`, `workgroup_size = 64`), `row_split = 2`, `block_rows = 16`, `block_cols = 32`, `d_split = hsk / 16`, `shmem_staging = 0`, `limit_occupancy_shmem = 0`, and `q_in_regs = true` when `n_rows >= 64`, `hsk == hsv` in `{64, 128}`, and K/V are `f16` or `q8_0`. This replaces the Wave64 plus 26/30 KB dummy shared-memory occupancy-limiter fallback on this path.

In `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` (non-MMQ scalar path), per-thread `Q` elements are hoisted into registers (`Q_reg`) before the K/V loop, `Vf` is prefetched before the `P * V` loop, and `fma()` is used for `Of` accumulation. Both `Q_REG_CACHE` and `V_PREFETCH` are gated on the existing `Q_IN_REGS` flag so untested non-AMD scalar targets do not take extra VGPR pressure. When `!LOGIT_SOFTCAP`, `Q`, mask/ALiBi slope, `FATTN_KQ_MAX_OFFSET`, and sinks are pre-scaled by `log2(e)` to use hardware `exp2()`, and `Mf` is scaled back by `ln(2)` when written for `split_k` reduction.

## Additional information

Tested on AMD Radeon RX 6800 XT (RADV NAVI21 / gfx1030, Mesa 26.2.5, Vulkan 1.4.354, glslc 2026.4, Linux 7.2.8), base commit `de96f03`.

`llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 2048,4096,8192 -n 128 -r 3 --delay 1` (t/s):

| KV | test | master | branch | change |
| --- | --- | ---: | ---: | ---: |
| f16 | pp2048 | 3189.68 | 3430.40 | +7.5% |
| f16 | pp4096 | 2889.45 | 3241.31 | +12.2% |
| f16 | pp8192 | 2423.04 | 2885.68 | +19.1% |
| f16 | tg128 | 90.14 | 91.40 | +1.4% |
| q8_0 | pp2048 | 3160.48 | 3351.68 | +6.0% |
| q8_0 | pp4096 | 2825.26 | 3159.26 | +11.8% |
| q8_0 | pp8192 | 2375.54 | 2828.17 | +19.1% |
| q8_0 | tg128 | 88.15 | 88.04 | -0.1% |

<details>
<summary>test-backend-ops perf and correctness results</summary>

`test-backend-ops perf -b Vulkan0 -o FLASH_ATTN_EXT` (`mask=1`, `prec=f32`):

| shape | master (us / TFLOPS) | branch (us / TFLOPS) | speedup |
| --- | ---: | ---: | ---: |
| hsk=64, nh=8, nr=4, kv=4096, nb=4096, f16 | 18824.7 / 7.30 | 10692.1 / 12.85 | 1.76x |
| hsk=128, nh=8, nr=4, kv=4096, nb=4096, f16 | 38462.8 / 7.15 | 17517.2 / 15.69 | 2.20x |
| hsk=64, nh=8, nr=8, kv=7680, nb=512, q8_0 | 11794.2 / 5.46 | 6321.8 / 10.19 | 1.87x |
| hsk=128, nh=2, nr=16, kv=4096, nb=512, q8_0 | 4978.6 / 6.90 | 2433.2 / 14.12 | 2.05x |
| hsk=128, nh=2, nr=16, kv=4096, nb=1024, q8_0 | 9950.7 / 6.91 | 4582.9 / 14.99 | 2.17x |
| hsk=64, nh=8, nr=4, kv=4096, nb=1, f16 | 14.59 / 2.30 | 12.90 / 2.60 | 1.13x |
| hsk=128, nh=8, nr=4, kv=4096, nb=1, f16 | 17.76 / 3.78 | 17.19 / 3.90 | 1.03x |

Correctness (`test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT`):
- Large-batch `hsk=64/128` (`nb in {64, 75, 128, 512, 513, 1024}`, `f16` and `q8_0`, sinks, softcap, `kv=16384`): 345/345 passed.
- General `hsk=64/128` sweep (`f16`, `f32`, `bf16`, `q8_0`, `q4_0`, causal/non-causal, sinks, softcap, `n_kv_max`, `q_head_padding`): 2862/2862 passed.

</details>

Feedback from RDNA 1, RDNA 3/4 (non-coopmat), or Windows AMDVLK is welcome.

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- Disclosure: all changes were reviewed and verified on local RX 6800 XT hardware with `test-backend-ops` and `llama-bench`.
