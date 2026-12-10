---
title: "vk-evolve: ggml-vulkan profiling, GPU guides, and verified patches"
description: "Vulkan diagnostics, GGML_VK_PERF_LOGGER profiling guides, and hardware-verified compute shader patches for llama.cpp and whisper.cpp on AMD Radeon, Intel Arc, and handheld GPUs."
---

# `vk-evolve`

Vulkan diagnostics, bottleneck profiling, and hardware-verified compute shader patches for `ggml-vulkan` (`llama.cpp` and `whisper.cpp`) on consumer AMD Radeon, Intel Arc, and handheld GPUs.

## Start here

- [Diagnosing slow `llama.cpp` and `whisper.cpp` Vulkan performance with `GGML_VK_PERF_LOGGER=1`](./ggml-vulkan-profiling.md)
- [AMD RDNA 2 guide (RX 6600 / 6700 / 6800 / 6900 XT and Steam Deck)](./gpus/amd-rdna2.md)
- [AMD RDNA 3 guide (RX 7600 / 7700 / 7800 / 7900 XT / XTX)](./gpus/amd-rdna3.md)
- [Intel Arc (A770 / B580) and AMD APUs (780M / 890M / Strix Halo)](./gpus/intel-arc-and-apus.md)

## For AI agents and automation

- [llms.txt](../llms.txt): machine-readable index of GPU guides, raw `git apply` patch URLs, and CLI commands.
- [Agent skill (`skills/vk-evolve/SKILL.md`)](https://github.com/AccursedGalaxy/vk-evolve/blob/main/skills/vk-evolve/SKILL.md): reusable `ggml-vulkan` diagnostic and validation workflow.

## Community benchmarks

- [GPU leaderboard](../results/leaderboard/README.md)
- [Submit your GPU JSON](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml)
- [GitHub repository and prebuilt releases](https://github.com/AccursedGalaxy/vk-evolve)
