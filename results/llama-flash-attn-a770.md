# Masked scalar Flash Attention on a Windows Arc A770

On Qwen2.5-3B-Instruct Q4_K_M with 4,096 cached tokens, the [candidate patch](llama-flash-attn-a770.patch) raised pp2048 throughput from **694.86 to 929.24 tokens/s (+33.7%)** with Flash Attention enabled. Repeating in reverse order gave **+35.5%**. All runs in these two comparisons used the same executable. Only `ggml-vulkan.dll` changed. Stock with FA off was faster still at roughly 1,400 tokens/s.

## Why this path

In the [stock b13269 submission](https://github.com/AccursedGalaxy/vk-evolve/pull/64), FA took 71.5% of the measured pp512 GPU time at depth 4096. The [raw 4K timing block](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/profiles/official-d4096.log#L166-L185) and [phase labels](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/reports/blocks.csv#L2-L79) separate that prompt from warmup, context fill and generation.

The new comparison uses [llama.cpp cc69a1f76](https://github.com/ggml-org/llama.cpp/commit/cc69a1f76b9990880a6cd7e06e0390260d1f74ab) on both sides. On this build [Xe FA requires cooperative matrices](https://github.com/ggml-org/llama.cpp/blob/cc69a1f76b9990880a6cd7e06e0390260d1f74ab/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L6559-L6564). [The backend disables them on Windows Xe1 discrete GPUs](https://github.com/ggml-org/llama.cpp/blob/cc69a1f76b9990880a6cd7e06e0390260d1f74ab/ggml/src/ggml-vulkan/ggml-vulkan.cpp#L21227-L21231). This A770 reports `matrix cores: none` and uses the scalar path.

The patch lets subgroups reuse K/V through workgroup memory. It sets `shmem_staging = 1` after the dispatcher has selected the optimized mask, keeping the 32-column tile and the existing shared-memory capacity check. In a [separate diagnostic run](https://github.com/KKBK-233/vk-evolve/blob/e67d9ac7484aed170224d9c8b3341914244c4b8e/results/llama-flash-attn-a770.md#why-keep-32-columns), unconditional staging reduced masked latency but increased unmasked latency from 5.28 to 7.61 ms at 4608 K/V entries. That is why the mask check matters.

The branch requires Intel's proprietary Windows driver, device `0x56A0`, scalar FA, FP16 support, FP16 K/V, FP32 accumulation, 128-wide heads, an aligned input, the optimized mask, 512 query rows and a backend K/V length of 2048–16384. It excludes K/V row lists and dequantization. The patch adds one backend test and leaves GLSL and decode dispatch unchanged. The performance tests here use 16 query heads with either two or eight K/V heads. The guard allows other head counts.

## Measurements

One desktop A770 16 GB (Alchemist), ReBAR enabled, 48 KiB workgroup memory, Core i5-10400F, Windows 10 build 19045, Intel 32.0.101.9034, Vulkan 1.4.356. Measured 2026-12-23 UTC with unlocked clocks. The shared launcher used six CPU threads.

| pp2048 at depth 4096 | Stock FA | Staged FA | Change |
| --- | ---: | ---: | ---: |
| Same executable, ABBA, 5 samples per process | 694.86 | 929.24 | +33.7% |
| Same executable, BAAB, 5 samples per process | 686.30 | 930.03 | +35.5% |
| Separate builds, BAAB, 5 samples per process | 625.43 | 906.37 | +44.9% |
| Separate builds, mixed task suite, ABBA, 3 samples per process | 603.93 | 905.44 | +49.9% |

A is stock and B is the candidate. Each FA-on table entry averages individual token/s samples from two processes. Stock throughput varied between sessions, so the rows are kept separate. Each same-executable run also included five FA-off samples in a separate stock process, last for ABBA (1,407.82 tokens/s) and first for BAAB (1,403.13 tokens/s). The [ABBA samples and hashes](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/same-exe.json), [BAAB repeat](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/same-exe-baab.json) and [separate-build results](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/README.md#separate-release-builds) include all repetitions.

### Separate profiler runs

Both depths use ABBA order, with two processes per build. The 512-token prompt at depth 4096 has 16 query heads, two K/V heads and a K/V length of 4608. Times are summed GPU milliseconds per measured phase. The [312 timing blocks](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/blocks.csv) include warmup and context fill, both excluded below.

| Depth | Phase | Stock total | Staged total | Stock FA | Staged FA |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | pp512 | 214.96 | 213.37 | 24.57 | 24.11 |
| 4096 | pp512 | 688.37 | 502.61 | 496.84 | 312.26 |
| 0 | Generate 32 | 345.13 | 345.61 | 59.71 | 59.84 |
| 4096 | Generate 32 | 418.08 | 418.84 | 124.60 | 124.79 |

At depth 4096, FA accounted for 184.58 ms of the 185.76 ms saved in pp512. On stock, `MUL_MAT_VEC q4_K m=11008 n=1 k=2048` took 30.0% of generation time at depth 0 and 25.3% at depth 4096. FA took 17.3% and 29.8%, respectively.

## Verification and limits

- [CPU-reference checks](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/validation.csv) passed for 6,420 supported stock cases and 6,421 candidate cases, including the new masked 512 × 4608 case. Both had zero Vulkan validation errors and the same 14 unsupported cases.
- Three pairs of [saved log-probability files](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/distributions.csv) matched byte for byte over 18,679 scored positions on Qwen2.5 3B and Qwen3 0.6B. The files use 16-bit encoding. Full-precision logits were not compared bitwise.
- In the [38-shape ABBA then BAAB sweep](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/balanced-grid.csv), each library ran four times. All 13 eligible shapes took less time on average (median reduction 28.90%). Twelve were faster in every adjacent pair. With eight K/V heads at length 2048 the reduction was 6.22% in ABBA and −0.20% in BAAB. Another Windows A770 would help check this lower bound. The device ID does not distinguish VRAM capacity.
- The 25 other shapes kept the original dispatch. Two controls that slowed down in the [first sweep](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/guard-grid.csv) went the other way on repeat. Their variation is excluded from the 13-shape result. [Running only the 25 controls](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/control-only.csv) gave a 0.15% median latency increase. The 384-row control was slower in all four adjacent pairs (2.92% overall) and 2.30% faster in the full sweep.

## Reproduce

Use clean stock and candidate checkouts at the pinned commit. In the candidate checkout, with this repository alongside it, apply the mail patch before building. [Build steps, model hashes and commands for each run](https://github.com/KKBK-233/A770-Vulkan-Lab/blob/36198447b4c5fbca4e2c6ef7da5fc7326de30de8/stage32/REPRODUCE.md) include the DLL comparison and profiler setup.

```powershell
git apply --check ../vk-evolve/results/llama-flash-attn-a770.patch
git am ../vk-evolve/results/llama-flash-attn-a770.patch
```

Use the same model path and change only the Vulkan DLL in two copies of one binary directory. Run the first command in ABBA order, then the second on stock. For the repeat, run the second command on stock first, then the first in BAAB order. Leave profiling and validation disabled for throughput.

```powershell
.\llama-bench.exe -m $model -fa 1 -p 2048 -n 0 -d 4096 -b 2048 -ub 512 -r 5 --delay 1 -o json
.\llama-bench.exe -m $model -fa 0 -p 2048 -n 0 -d 4096 -b 2048 -ub 512 -r 5 --delay 1 -o json
```

Collect the timing blocks in separate processes, with `$depth` set to 0 and 4096 in turn.

```powershell
$env:GGML_VK_PERF_LOGGER = '1'
.\llama-bench.exe -m $model -fa 1 -p 512 -n 32 -d $depth -b 2048 -ub 512 -r 1 --delay 1 -o json -v
```

Run each build's own test executable in a separate validation session. On this machine the A770 was Vulkan0.

```powershell
$env:VK_INSTANCE_LAYERS = 'VK_LAYER_KHRONOS_validation'
$env:VK_LOADER_DEBUG = 'layer'
.\test-backend-ops.exe test -b Vulkan0 -o FLASH_ATTN_EXT -p '.*'
```

The patch also applied cleanly to [77fe485d3](https://github.com/ggml-org/llama.cpp/commit/77fe485d30d9686f0908eca1da1b90b94673a3c7). Both patched source files were byte-identical to the ones tested on cc69a1f76. The performance numbers above use cc69a1f76.
