---
title: "Vulkan profiling and benchmarks on Intel Arc (A770 / B580) and AMD APUs (Radeon 780M / 890M / Strix Halo)"
description: "Check ReBAR / BAR1 limits, cooperative-matrix capabilities, and capture per-op GGML_VK_PERF_LOGGER=1 profiles for llama.cpp and whisper.cpp on Intel Arc and AMD integrated GPUs."
target_repo: "ggml-org/llama.cpp"
backend: "ggml-vulkan"
gpus: ["Intel Arc A770", "Intel Arc B580", "AMD Radeon 780M", "AMD Radeon 890M", "AMD Strix Halo", "Steam Deck"]
driver: "Mesa ANV / Mesa RADV / Intel Windows Vulkan / AMD Windows Vulkan"
ops: ["FLASH_ATTN_EXT", "MUL_MAT", "MUL_MAT_VEC"]
status: "needs-hardware-test"
---

# Vulkan profiling on Intel Arc (A770 / B580) and AMD APUs (780M / 890M / Strix Halo)

Most public Vulkan benchmarks for Intel Arc and AMD APUs stop at total tokens/sec and CLI flags (`--mmap 0`, `-ngl 99`, `-fa 1`). To see whether a slowdown comes from `FLASH_ATTN_EXT`, `MUL_MAT`, `MUL_MAT_VEC`, driver limits, or memory bandwidth, you need hardware capability checks alongside a `GGML_VK_PERF_LOGGER=1` per-op log.

## 1. Check driver capabilities and BAR1 / ReBAR limits

On Intel Arc (Alchemist A770 and Battlemage B580), disabled Resizable BAR (256 MiB BAR1 aperture) or older Mesa ANV builds cause severe Vulkan slowdowns. On APUs and multi-GPU laptops, `llama.cpp` can also pick the wrong Vulkan device or hit unified-memory limits.

Run `vk-evolve doctor` (prebuilt Linux and Windows binaries on the [Releases page](https://github.com/AccursedGalaxy/vk-evolve/releases)) to inspect every Vulkan device:

```bash
vk-evolve doctor
```

It prints device-local VRAM, host-visible VRAM (flagging 256 MiB BAR1 limits), subgroup sizes, `VK_KHR_cooperative_matrix`, `VK_KHR_shader_integer_dot_product`, and software-renderer fallbacks (`llvmpipe` / `lavapipe`).

## 2. Capture a stock `llama-bench` baseline and per-op trace

No CLI install is required. With an official [`ggml-org/llama.cpp` Vulkan release](https://github.com/ggml-org/llama.cpp/releases):

```bash
# Standard Qwen2.5-3B Q4_K_M JSON benchmark
llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 -o json > bench.json

# Per-op Vulkan kernel timing log
GGML_VK_PERF_LOGGER=1 llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 2>&1 | tee vk-perf.log
```

For `whisper.cpp` on Radeon 780M / 890M, Strix Halo, or Intel Arc:

```bash
GGML_VK_PERF_LOGGER=1 whisper-bench -m ggml-large-v3-turbo-q5_0.bin -t 8 2>&1 | tee whisper-perf.log
```

## 3. What is currently missing (and needed to unlock upstream PRs)

We do not own Intel Arc, Radeon 780M/890M, or Strix Halo hardware yet, so these targets have zero in-repo shader patches today. The highest-value submissions right now are:

- Intel Arc A770 (Alchemist) and B580 (Battlemage): `GGML_VK_PERF_LOGGER=1` logs comparing `Q4_K_M`, `Q6_K`, and `Q8_0` prefill (`pp512`, `pp2048`) and decode (`tg128`) on Mesa ANV (26.1+) or Windows.
- AMD Radeon 780M / 890M and Strix Halo (RDNA 3 / 3.5): `llama-bench` JSON plus `whisper-bench` per-op traces to check whether `NORM_MUL_ADD` and `Batch-N MUL_MAT_ADD` help unified-memory APUs the same way they help RX 6800 XT.
- Steam Deck (Van Gogh RDNA 2): `llama-bench` JSON to check whether RDNA 2 `tg128` and `flash_attn` patches scale down cleanly to 8 CUs.

Paste `bench.json` (and optionally the top lines of `vk-perf.log`) into the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml) to add your GPU to the [community leaderboard](../../results/leaderboard/README.md).
