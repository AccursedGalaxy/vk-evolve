# Community GPU leaderboard (`ggml-vulkan`)

Standard `llama.cpp` Vulkan throughput numbers and `GGML_VK_PERF_LOGGER=1` bottleneck profiles from consumer AMD, Intel, and handheld GPUs. Contributions work with either stock `llama-bench` (no `vk-evolve` binary needed) or `vk-evolve bench`.

## `llama.cpp` Vulkan benchmark (`Qwen2.5-3B-Instruct-Q4_K_M`, `-fa 1`)

| GPU | Driver / OS | ReBAR | CoopMat | `pp512` (t/s) | `pp2048` (t/s) | `tg128` (t/s) | `tg128 @ d=4096` | Build | File |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | --- | --- |
| AMD Radeon RX 9070 (RADV GFX1201) | Mesa 26.2.4-1ubuntu1~26.04.1 / Linux | Yes | Yes | 7429.18 | 7081.51 | 190.81 | 181.33 | `efa8709` | [amd-rx-9070-radv-llama.json](amd-rx-9070-radv-llama.json) |
| AMD Radeon RX 6800 XT (RADV NAVI21) | Mesa 26.2.5-arch1.1 / Linux | Yes | No | 3625.88 | 3311.32 | 169.90 | 156.19 | `756aea708` | [amd-rx-6800-xt-radv-llama.json](amd-rx-6800-xt-radv-llama.json) |
| Intel Arc B580 | Intel Arc 32.0.101.9154 / Windows | - | - | 6233.55 | 6005.01 | 135.77 | 122.04 | `467be7e23` | [intel-arc-b580-windows-llama.json](intel-arc-b580-windows-llama.json) |
| Intel Arc A770 | Intel Arc 32.0.101.9034 / Windows | - | - | 2376.15 | 1783.33 | 96.62 | 78.48 | `467be7e23` | [intel-arc-a770-windows-llama.json](intel-arc-a770-windows-llama.json) |

**Intel Arc B580** The [Windows profile](https://github.com/AccursedGalaxy/vk-evolve/issues/53#issuecomment-7751110432) confirms ReBAR and KHR cooperative matrices. Its 35 timing blocks include prompt processing and warmup. The [decode breakdown](../../docs/gpus/intel-arc-and-apus.md#arc-b580-on-windows) uses the 32 generated tokens.

**Intel Arc A770** ReBAR enabled. The driver exposes KHR cooperative matrices, but stock b13269 reports `matrix cores: none`. The profile includes warmup. In a separate d=4096 trace, `FLASH_ATTN_EXT` took 471.25 of 658.75 ms (71.5%) in the measured 512-token prompt block.

## Throughput with 4,096 tokens in context

Throughput is in tokens per second. Each percentage shows the change from an empty context on the same system. The sample count `n` is the same at both depths. A dash means a measurement is missing, the counts differ, or either count is below three.

| GPU | 512 prompt tokens | 2,048 prompt tokens | 128 generated tokens | Largest share of profiled GPU time |
| --- | ---: | ---: | ---: | --- |
| [AMD Radeon RX 9070 (RADV GFX1201)](amd-rx-9070-radv-llama.json) | 5633.96 (-24.2%, n=10) | 5740.38 (-18.9%, n=10) | 181.33 (-5.0%, n=10) | `MUL_MAT` (41.8%) |
| [AMD Radeon RX 6800 XT (RADV NAVI21)](amd-rx-6800-xt-radv-llama.json) | 2457.22 (-32.2%, n=3) | 2314.50 (-30.1%, n=3) | 156.19 (-8.1%, n=3) | `MUL_MAT` (52.3%) |
| [Intel Arc B580](intel-arc-b580-windows-llama.json) | 4844.82 (-22.3%, n=3) | 4763.69 (-20.7%, n=3) | 122.04 (-10.1%, n=3) | `MUL_MAT` (35.1%) |
| [Intel Arc A770](intel-arc-a770-windows-llama.json) | 807.40 (-66.0%, n=3) | 708.97 (-60.2%, n=3) | 78.48 (-18.8%, n=3) | `MUL_MAT` (65.2%) |

Builds, drivers and clock settings can differ across systems. Small changes may reflect run-to-run variation. The operation shares come from separate profiling runs and cannot explain the change at 4,096 tokens on their own.

## Bottleneck profiles (`GGML_VK_PERF_LOGGER=1`)

| GPU | Driver / OS | ReBAR | CoopMat | Workload | Total GPU ms | Top bottleneck | File |
| --- | --- | :---: | :---: | --- | ---: | --- | --- |
| AMD Radeon RX 9070 (RADV GFX1201) | Mesa 26.2.4-1ubuntu1~26.04.1 / Linux | Yes | Yes | `llama-qwen2.5-3b-q4_k_m` | 344.19 | `MUL_MAT` (41.8%), `MUL_MAT_VEC` (20.9%) | [amd-rx-9070-radv-llama.json](amd-rx-9070-radv-llama.json) |
| AMD Radeon RX 6800 XT (RADV NAVI21) | Mesa 26.2.5-arch1.1 / Linux | Yes | No | `llama-qwen2.5-3b-q4_k_m` | 477.12 | `MUL_MAT` (52.3%), `MUL_MAT_VEC` (19.8%) | [amd-rx-6800-xt-radv-llama.json](amd-rx-6800-xt-radv-llama.json) |
| Intel Arc B580 | Intel Arc 32.0.101.9154 / Windows | - | - | `llama-qwen2.5-3b-q4_k_m` | 569.96 | `MUL_MAT` (35.1%), `MUL_MAT_VEC` (20.7%) | [intel-arc-b580-windows-llama.json](intel-arc-b580-windows-llama.json) |
| Intel Arc A770 | Intel Arc 32.0.101.9034 / Windows | - | - | `llama-qwen2.5-3b-q4_k_m` | 1401.19 | `MUL_MAT` (65.2%), `MUL_MAT_VEC` (9.9%) | [intel-arc-a770-windows-llama.json](intel-arc-a770-windows-llama.json) |
| AMD Radeon RX 6800 XT (RADV NAVI21) | Mesa 26.2.5-arch1.1 / Linux | Yes | No | `whisper-large-v3-turbo-q5_0` | 1118.30 | `MUL_MAT` (36.8%), `FLASH_ATTN_EXT` (19.3%) | [amd-rx-6800-xt-radv.json](amd-rx-6800-xt-radv.json) |

## Add your GPU

Results from AMD RX 6000, RX 7000, and RX 9000 GPUs, Steam Deck, ROG Ally, AMD Strix Halo, and Intel Arc (A770, B580, Core Ultra iGPU) are welcome.

### Option 1: Stock `llama.cpp` (no `vk-evolve` binary needed)

1. Download a Vulkan build from [`ggml-org/llama.cpp` Releases](https://github.com/ggml-org/llama.cpp/releases) and [`qwen2.5-3b-instruct-q4_k_m.gguf`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf) (1.96 GiB).
2. Run the standard benchmark and save the JSON output:

```bash
llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 -o json > bench.json
```

3. Optionally capture a quick per-op breakdown:

```bash
GGML_VK_PERF_LOGGER=1 llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512 -n 32 -r 1 > perf.log 2>&1
```

4. Paste `bench.json` (and optional `perf.log`) into the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml). Maintainers import it with `vk-evolve bench --from-json`.

### Option 2: One-command `vk-evolve bench`

Download a prebuilt Linux or Windows binary from [GitHub Releases](https://github.com/AccursedGalaxy/vk-evolve/releases) (or build with `cargo build --release --locked`), then run:

```bash
# Downloads and caches pinned official llama.cpp + Qwen2.5-3B-Instruct-Q4_K_M, runs the suite,
# collects Vulkan ReBAR/CoopMat/subgroup diagnostics + op profile, and writes a JSON file
vk-evolve bench

# Or point at your own llama-bench binary and model
vk-evolve bench --llama-bench ./llama-bench --model ./qwen2.5-3b-instruct-q4_k_m.gguf
```

Upload the generated JSON file via the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml) or open a PR adding it under `results/leaderboard/` (run `vk-evolve leaderboard render` and `vk-evolve leaderboard validate --check-readme` if submitting a PR locally).

### Option 3: Profile any `whisper.cpp` or `llama.cpp` workload

```bash
vk-evolve doctor
vk-evolve profile \
  --workload whisper-large-v3-turbo-q5_0 \
  --export results/leaderboard/<vendor>-<gpu>-<driver>.json \
  -- whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin -f samples/jfk.wav -t 8
```
