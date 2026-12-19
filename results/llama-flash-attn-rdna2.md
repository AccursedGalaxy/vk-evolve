# `llama.cpp` RDNA 2 `flash_attn` optimization results

[`llama.cpp` merged #34153](https://github.com/ggml-org/llama.cpp/pull/34153) on December 19, 2026. Builds containing [`50e24fd`](https://github.com/ggml-org/llama.cpp/commit/50e24fd01401215f3d090d3dc639d6c242d7de1c) already include the optimization.

These measurements compare the original patch with `de96f03` on an RX 6800 XT. The merged code checks shared memory after selecting the Wave32 settings and also allows eligible AMD APUs to use this path. The tests below predate those changes.

## Environment

- Date: 2026-12-08
- GPU: AMD Radeon RX 6800 XT (RADV NAVI21 / `gfx1030`, 16 GB VRAM, Wave32/64, 64 KB LDS, no `VK_KHR_cooperative_matrix`)
- CPU: AMD Ryzen 7 5800X (8c/16t)
- Driver / Vulkan: Mesa 26.2.5-arch1.1, Vulkan API 1.4.354, `glslc 2026.4`
- Kernel: Linux `7.2.8-9-omarchy`
- `llama.cpp` base commit: `de96f03cdc2114d6f00a2eae251e8ec800957907`
- Patch: [`results/llama-flash-attn-rdna2.patch`](llama-flash-attn-rdna2.patch)

## Changes

1. `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp` (non-MMQ scalar path):
   - Hoist `Q` loads into `Q_reg` registers across the `K`/`V` loop (gated on upstream `Q_IN_REGS` so untested non-AMD scalar GPUs do not take extra VGPR pressure).
   - Pre-scale `Q_reg` and mask/bias/sinks by `log2(e)` and use hardware `exp2()` when `!LOGIT_SOFTCAP`.
   - Prefetch `Vf` and use `fma()` in the `O` accumulation loop (gated on `Q_IN_REGS`).
2. `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`get_fa_tuning_params_scalar`):
   - For discrete AMD RDNA (non-GCN, `!uma`, `subgroup_size_control`, `subgroup_min_size <= 32`, `n_rows >= 64`, `hsk == hsv` in `{64, 128}`, `F16` or `Q8_0` KV): use `subgroup_size=32`, `row_split=2`, `workgroup_size=64`, `block_rows=16`, `block_cols=32`, `d_split=hsk/16`, `shmem_staging=0`, `limit_occupancy_shmem=0`, `q_in_regs=true`.

## Standalone `fa_bench` (`hsk=128` sweep, `128x16x1024x1024`, FP64 CPU ref, `validation=on`)

All passing configs had `val_errors=0`, `non_finite=0`, and `max_abs_err <= 1.65e-4`.

| Config (`sg / wg / rs / ds / br / bc / lim`) | Median (us) | TFLOPS | Speedup |
| --- | ---: | ---: | ---: |
| Stock RDNA 2 (`64 / 256 / 1 / 8 / 8 / 32 / 1920`) | 886.36 | 9.69 | 1.00x |
| No limiter (`64 / 256 / 1 / 8 / 8 / 32 / 0`) | 878.68 | 9.78 | 1.01x |
| Wave32 (`32 / 64 / 2 / 8 / 8 / 32 / 0`) | 512.96 | 16.75 | 1.73x |
| Wave32 winner (`32 / 64 / 2 / 8 / 16 / 32 / 0`) | 487.68 | 17.61 | 1.82x |
| Wave32 (`32 / 128 / 4 / 8 / 16 / 64 / 0`) | 512.96 | 16.75 | 1.73x |
| Wave32 (`32 / 128 / 4 / 8 / 16 / 32 / 0`) | 524.72 | 16.37 | 1.69x |

## `llama.cpp` `test-backend-ops` results (`Vulkan0`, RX 6800 XT)

### Correctness (`test-backend-ops test`)

- General `hsk=64` and `hsk=128` (`f16`, `f32`, `bf16`, `q8_0`, `q4_0`, causal/non-causal, sinks, softcap, `n_kv_max`, `q_head_padding`): 2,862/2,862 OK (0 failures before 60s wrapper timeout).
- Targeted large-batch `hsk=64` and `hsk=128` (`nb in {64, 75, 128, 512, 513, 1024}`, `f16` and `q8_0`, including `kv=16384`, sinks, softcap, large logits): 345/345 passed (`rc=0`).

### Performance (`test-backend-ops perf`, guarded via `benchmarks/safe_gpu_run.sh`)

| Shape (`FLASH_ATTN_EXT`, `mask=1`, `prec=f32`) | Stock (us) | Stock (TFLOPS) | Patched (us) | Patched (TFLOPS) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hsk=64,  nh=8, nr=4, kv=4096, nb=4096, f16` | 18,824.72 | 7.30 | 10,692.06 | 12.85 | 1.76x |
| `hsk=128, nh=8, nr=4, kv=4096, nb=4096, f16` | 38,462.81 | 7.15 | 17,517.19 | 15.69 | 2.20x |
| `hsk=64,  nh=8, nr=8, kv=7680, nb=512,  q8_0` | 11,794.16 | 5.46 | 6,321.81 | 10.19 | 1.87x |
| `hsk=128, nh=2, nr=16, kv=4096, nb=512, q8_0` | 4,978.59 | 6.90 | 2,433.19 | 14.12 | 2.05x |
| `hsk=128, nh=2, nr=16, kv=4096, nb=1024, q8_0` | 9,950.71 | 6.91 | 4,582.93 | 14.99 | 2.17x |
| `hsk=64,  nh=8, nr=4, kv=4096, nb=1, f16` (decode) | 14.59 | 2.30 | 12.90 | 2.60 | 1.13x |
| `hsk=128, nh=8, nr=4, kv=4096, nb=1, f16` (decode) | 17.76 | 3.78 | 17.19 | 3.90 | 1.03x |

## End-to-end `llama-bench` results (`Qwen2.5-3B-Instruct Q4_K_M`, `Vulkan0`, `-fa 1`, `-r 3 --delay 1`)

Model: `qwen2.5-3b-instruct-q4_k_m.gguf` (1.95 GiB, 3.40 B params, 36 layers, GQA 16Q/2KV, `hsk=hsv=128`).

| KV cache | Test | Stock (t/s) | Patched (t/s) | Gain |
| --- | --- | ---: | ---: | ---: |
| `f16` / `f16` | `pp2048` | 3189.68 ± 4.09 | 3430.40 ± 9.64 | +7.5% |
| `f16` / `f16` | `pp4096` | 2889.45 ± 6.29 | 3219.96 ± 3.69 | +11.4% |
| `f16` / `f16` | `pp8192` | 2423.04 ± 6.26 | 2864.19 ± 0.44 | +18.2% |
| `f16` / `f16` | `tg128` | 90.14 ± 0.22 | 90.79 ± 0.08 | +0.7% |
| `q8_0` / `q8_0` | `pp2048` | 3160.48 ± 3.31 | 3351.68 ± 28.44 | +6.0% |
| `q8_0` / `q8_0` | `pp4096` | 2825.26 ± 7.14 | 3159.26 ± 11.73 | +11.8% |
| `q8_0` / `q8_0` | `pp8192` | 2375.54 ± 13.80 | 2828.17 ± 10.41 | +19.1% |
| `q8_0` / `q8_0` | `tg128` | 88.15 ± 0.52 | 88.04 ± 0.63 | -0.1% |

## Reproduction commands

```bash
# End-to-end llama-bench (F16 and Q8_0 KV)
./benchmarks/safe_gpu_run.sh --timeout 90 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -ctk f16 -ctv f16 -p 2048,4096,8192 -n 128 -r 3 --delay 1
./benchmarks/safe_gpu_run.sh --timeout 90 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -ctk q8_0 -ctv q8_0 -p 2048,4096,8192 -n 128 -r 3 --delay 1

# F16 prefill + decode
./benchmarks/safe_gpu_run.sh --timeout 30 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/test-backend-ops perf -b Vulkan0 -o FLASH_ATTN_EXT \
  -p 'hsk=(64|128),hsv=(64|128),nh=8,nr23=\[4,1\],kv=4096,nb=(1|4096),.*type_K=f16'

# Q8_0 prefill
./benchmarks/safe_gpu_run.sh --timeout 30 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/test-backend-ops perf -b Vulkan0 -o FLASH_ATTN_EXT \
  -p 'hsk=128,hsv=128,nh=2,nr23=\[16,1\],kv=4096,nb=(512|1024),.*type_K=q8_0|hsk=64,hsv=64,nh=8,nr23=\[8,1\],kv=7680,nb=512,.*type_K=q8_0'

# Large-batch correctness
./benchmarks/safe_gpu_run.sh --timeout 45 --cooldown 2 -- \
  ./build/llama.cpp/build/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT \
  -p 'hsk=(64|128),hsv=(64|128),.*nb=(64|75|128|512|513|1024),.*type_K=(f16|q8_0)'
```
