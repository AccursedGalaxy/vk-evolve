# RX 7900 XTX Vulkan vs ROCm Q6_K baseline

Stock `llama.cpp` measurements on an AMD Radeon RX 7900 XTX (RDNA 3), summarized from public profiling data posted in `ggml-org/llama.cpp#34180`. No shader or backend patches were applied in these runs.

## Hardware and software

- GPU: AMD Radeon RX 7900 XTX (24 GiB VRAM, 64 KiB compute shared memory, `VK_KHR_cooperative_matrix` enabled)
- CPU and memory: AMD Ryzen 9 7900X, 64 GB DDR5
- OS and drivers: Linux 7.0.0-44-generic, RADV Mesa 25.2.8, Vulkan API 1.4.318, ROCm 10.0.0 (`rocprofv3` 1.3.5)
- `llama.cpp`: `b12969`, commit `74e7f44650e264c311e777cd894e24f9847dc050` (GNU 11.4.0 for Vulkan, GNU 13.3.0 for ROCm)

## Isolated `MUL_MAT` comparison

Command run three times independently on each backend with profiling disabled (`-b Vulkan1` and `-b ROCm0`):

```sh
./test-backend-ops perf -b Vulkan1 -o MUL_MAT \
  -p 'type_a=(q8_0|q4_K|q5_K|q6_K),type_b=f32,m=4096,n=512,k=14336,bs=\[1,1\]'
```

Median of three uninstrumented invocation averages (`effective TFLOPS = 2*m*n*k / seconds / 1e12`, `ROCm advantage = Vulkan_us / ROCm_us - 1`):

| Format | Vulkan median (us) | Vulkan range (us) | ROCm median (us) | ROCm range (us) | Vulkan TFLOPS | ROCm TFLOPS | ROCm advantage |
|---|---:|---|---:|---|---:|---:|---:|
| `q4_K` | 1224.48 | 1223.00 to 1230.55 | 1125.86 | 1115.01 to 1128.77 | 49.11 | 53.41 | +8.76% |
| `q5_K` | 1272.68 | 1271.41 to 1280.85 | 1169.17 | 1169.16 to 1170.30 | 47.25 | 51.43 | +8.85% |
| `q6_K` | 1625.31 | 1616.06 to 1634.19 | 1093.34 | 1091.49 to 1093.72 | 37.00 | 55.00 | +48.66% |
| `q8_0` | 1167.87 | 1153.85 to 1170.03 | 1066.54 | 1034.40 to 1071.49 | 51.49 | 56.38 | +9.50% |

The three individual `q6_K` invocation averages were 1616.06, 1625.31, and 1634.19 us on Vulkan, compared to 1093.72, 1091.49, and 1093.34 us on ROCm. While `q4_K`, `q5_K`, and `q8_0` stay within 8.8% to 9.5% of ROCm on this shape, `q6_K` trails by 48.66%.

Small stock CPU-reference correctness cases (`m=16, n=1, k=256`) passed 15/15 on both backends. Stock `test-backend-ops test` has no test case matching `m=4096, n=512, k=14336`.

## End-to-end `llama-bench` baselines

Measured on 35B.A3B MoE GGUFs (`-fa on -ctk f16 -ctv f16 -p 512,2048 -n 128 -b 2048 -ub 512 -t 12 --fit-target 1536 --fit-ctx 4096`, mean of 3 uninstrumented repetitions, tokens/s):

| GGUF | pp512 Vulkan | pp512 ROCm | pp2048 Vulkan | pp2048 ROCm | tg128 Vulkan | tg128 ROCm |
|---|---:|---:|---:|---:|---:|---:|
| `Q4_K_M` | 2436.77 | 2820.41 | 3118.97 | 3440.17 | 107.10 | 91.87 |
| `Q6_K` | 736.73 | 1520.72 | 1135.08 | 1667.32 | 59.85 | 55.68 |
| `Q8_0` | 414.38 | 792.63 | 676.71 | 1176.41 | 39.63 | 40.90 |

At `pp2048`, ROCm leads Vulkan by 10.3% on `Q4_K_M`, 46.9% on `Q6_K`, and 73.8% on `Q8_0`. The `Q4_K_M` file has 56.38B parameters (42 layers) while `Q6_K` and `Q8_0` have 55.52B parameters (41 layers), and auto-fit GPU/CPU placement differs across backends, so cross-quant end-to-end comparisons are confounded.

## Vulkan operation profile (`GGML_VK_PERF_LOGGER=1`)

Summed multi-token operation times across the single profiled invocation (includes warmup and multiple prefill workloads):

| GGUF | `MUL_MAT` (ms) | `MUL_MAT_ID` (ms) | `FLASH_ATTN_EXT` (ms) |
|---|---:|---:|---:|
| `Q4_K_M` | 648.67 | 644.40 | 33.26 |
| `Q6_K` | 982.99 | 762.79 | 35.72 |
| `Q8_0` | 965.39 | 666.33 | 36.73 |

Selected `q6_K` multi-token shapes from the `Q6_K` Vulkan trace:

| Op | Shape | Count | Total (ms) | Weighted mean (us) |
|---|---|---:|---:|---:|
| `MUL_MAT` | `q6_K m=12288 n=512 k=2048` | 300 | 212.93 | 709.78 |
| `MUL_MAT` | `q6_K m=2048 n=512 k=4096` | 400 | 117.91 | 294.78 |
| `MUL_MAT` | `q6_K m=512 n=512 k=2048` | 980 | 67.03 | 68.40 |
| `MUL_MAT` | `q6_K m=8192 n=512 k=2048` | 110 | 55.26 | 502.35 |
| `MUL_MAT_ID` | `q6_K m=512 n=8 k=2048 n_expert=256 batch=512` | 780 | 505.55 | 648.13 |
| `MUL_MAT_ID` | `q6_K m=2048 n=8 k=512 n_expert=256 batch=512` | 390 | 257.25 | 659.61 |

On the matched expert shape `MUL_MAT_ID m=512 n=8 k=2048 n_expert=256 batch=512` (780 operations), weighted mean per operation was 531.36 us for `q4_K`, 648.13 us for `q6_K`, and 559.04 us for `q8_0`.
