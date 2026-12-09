# Community GPU leaderboard (`ggml-vulkan`)

`GGML_VK_PERF_LOGGER=1` bottleneck profiles from consumer AMD, Intel, and handheld GPUs. Each entry is a single JSON file written by `vk-evolve profile --export`.

## Current entries

| GPU | Driver / OS | ReBAR | CoopMat | Workload | Total GPU ms | Top bottleneck | File |
| --- | --- | :---: | :---: | --- | ---: | --- | --- |
| AMD Radeon RX 6800 XT (RADV NAVI21) | Mesa 26.2.5-arch1.1 / Linux | Yes | No | `whisper-large-v3-turbo-q5_0` | 1118.30 | `MUL_MAT` (36.8%), `FLASH_ATTN_EXT` (19.3%) | [amd-rx-6800-xt-radv.json](amd-rx-6800-xt-radv.json) |

## Add your GPU

Entries are especially helpful for RX 6600, 6700 XT, 7800 XT, 9070 XT, Steam Deck, ROG Ally, AMD Strix Halo (8060S), and Intel Arc (A770, B580, Core Ultra iGPU).

```bash
# 1. Check your Vulkan setup
vk-evolve doctor

# 2. Profile your whisper.cpp or llama.cpp workload and export JSON
vk-evolve profile \
  --workload whisper-large-v3-turbo-q5_0 \
  --export results/leaderboard/<vendor>-<gpu>-<driver>.json \
  -- whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin -f samples/jfk.wav -t 8

# 3. Validate and regenerate the table
vk-evolve leaderboard render
vk-evolve leaderboard validate --check-readme

# 4. Open a PR with your JSON file and updated README.md
```
