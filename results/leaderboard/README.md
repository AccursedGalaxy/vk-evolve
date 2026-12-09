# Community GPU leaderboard (`ggml-vulkan`)

`GGML_VK_PERF_LOGGER=1` bottleneck profiles from consumer AMD, Intel, and handheld GPUs. Each entry is a single JSON file written by `vk-evolve profile --export`.

## Current entries

| GPU | Driver / OS | ReBAR | CoopMat | Workload | Total GPU ms | Top bottleneck | File |
| --- | --- | :---: | :---: | --- | ---: | --- | --- |
| AMD Radeon RX 6800 XT (RADV NAVI21) | Mesa 26.2.5-arch1.1 / Linux | Yes | No | `whisper-large-v3-turbo-q5_0` | 1118.30 | `MUL_MAT` (36.8%), `FLASH_ATTN_EXT` (19.3%) | [amd-rx-6800-xt-radv.json](amd-rx-6800-xt-radv.json) |

## Add your GPU

Results from AMD RX 6000, RX 7000, and RX 9000 GPUs, Steam Deck, ROG Ally, AMD Strix Halo, and Intel Arc (A770, B580, Core Ultra iGPU) are welcome.

1. Download a prebuilt Linux or Windows binary from [GitHub Releases](https://github.com/AccursedGalaxy/vk-evolve/releases), or build from source with `cargo build --release --locked`.
2. Check your Vulkan device index and driver with `vk-evolve doctor`.
3. Run `vk-evolve profile --export` on a `whisper.cpp` or `llama.cpp` command. On multi-GPU or iGPU+dGPU systems, pass `--gpu <index>` from `vk-evolve doctor` (or set `GGML_VK_VISIBLE_DEVICES`). File names must use lowercase ASCII letters, digits, `-`, or `_` and end in `.json`. Software renderers (`llvmpipe`, `swiftshader`) are rejected.
4. Regenerate the table, validate locally, and open a PR with your JSON file and the updated `results/leaderboard/README.md`.

```bash
# 1. Check your Vulkan setup and GPU index
vk-evolve doctor

# 2a. Profile whisper.cpp and export JSON
vk-evolve profile \
  --workload whisper-large-v3-turbo-q5_0 \
  --export results/leaderboard/<vendor>-<gpu>-<driver>.json \
  -- whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin -f samples/jfk.wav -t 8

# 2b. Or profile llama.cpp (pass --gpu <index> if you have multiple GPUs)
vk-evolve profile \
  --workload llama-qwen2.5-3b-q4_k_m \
  --export results/leaderboard/<vendor>-<gpu>-<driver>-llama.json \
  -- llama-bench -m models/qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512 -n 128 -r 1

# 3. Regenerate the table and validate before opening a PR
vk-evolve leaderboard render
vk-evolve leaderboard validate --check-readme
```
