# Launch drafts and upstream PR status

Checked on 2026-12-09.

## Upstream PR status

- `ggml-org/llama.cpp#34153` (OPEN): no human review yet. `ggml-gh-bot` flagged one hard-wrapped comment at `ggml/src/ggml-vulkan/ggml-vulkan.cpp:1355` (unwrap that comment to clear the check).
- `ggml-org/whisper.cpp#4244` (OPEN): no comments or reviews yet.
- `ggml-org/llama.cpp` Discussion #10879: posted RDNA 2 #34153 baseline/PR comparison and profile invite at https://github.com/ggml-org/llama.cpp/discussions/10879#discussioncomment-20248597.

## r/LocalLLaMA

Title: `vk-evolve: Vulkan bottleneck profiler and shader tuner for llama.cpp and whisper.cpp on AMD, Intel, and handheld GPUs`

I spent the past few days profiling `ggml-vulkan` on an RX 6800 XT (RDNA 2, Mesa RADV) and turned the scripts into a single-binary Rust CLI called `vk-evolve`:

https://github.com/AccursedGalaxy/vk-evolve

What came out of profiling so far on RX 6800 XT:

- `llama.cpp` scalar Flash Attention (`f16` / `q8_0` KV): switching RDNA 2 to Wave32 with `Q` hoisted in registers, `exp2()`, and `fma()` gave 1.76x to 2.20x faster `FLASH_ATTN_EXT` ops and +18% to +19% `pp8192` on Qwen2.5-3B Q4_K_M (`ggml-org/llama.cpp#34153`).
- `whisper.cpp` decoder: folding `Q`/`K` scaling into `flash_attn_ext` (`ggml-org/whisper.cpp#4244`) plus fused `NORM_MUL_ADD`, small-batch `MUL_MAT_ADD`, and a `Q5_0` MMVQ bypass gave 1.23x end-to-end speedup on `large-v3-turbo-q5_0` and 1.39x on `base.en`.

What the CLI does (no Vulkan SDK or Python required):

- `vk-evolve doctor` checks your Vulkan driver directly for VRAM, ReBAR and 256 MiB BAR1 limits, subgroup sizes, `VK_KHR_cooperative_matrix`, and software-renderer fallbacks.
- `vk-evolve profile` wraps a `llama.cpp` or `whisper.cpp` run with `GGML_VK_PERF_LOGGER=1` (or reads a saved log) and ranks op families by GPU time.
- `vk-evolve eval` and `vk-evolve sweep` compile candidate GLSL shaders, verify against Vulkan validation layers and an FP64 CPU reference, and benchmark with cooldown pacing.

I only have an RX 6800 XT locally. If you run Vulkan inference on an RX 6600, 6700 XT, 7800 XT, 9070 XT, Steam Deck, ROG Ally, Strix Halo, or Intel Arc, `vk-evolve profile --export` writes a JSON profile you can drop into `results/leaderboard/` so we can see which ops dominate on other hardware.

## Show HN

Title: `Show HN: vk-evolve, a Vulkan bottleneck profiler and shader tuner for ggml-vulkan`

Repo: https://github.com/AccursedGalaxy/vk-evolve

`vk-evolve` is a single-binary Rust CLI for inspecting Vulkan setups, profiling `GGML_VK_PERF_LOGGER=1` traces, and verifying GLSL compute-shader changes for `llama.cpp` and `whisper.cpp` on consumer GPUs without CUDA.

I built it while tuning `ggml-vulkan` on an AMD RX 6800 XT (RDNA 2, Mesa RADV), which has no `VK_KHR_cooperative_matrix` support. Two findings from that run are currently open upstream:

- `ggml-org/llama.cpp#34153`: Wave32 scalar Flash Attention with `Q` in registers, `exp2()`, and `fma()` improved `FLASH_ATTN_EXT` by 1.76x to 2.20x and `pp8192` on Qwen2.5-3B Q4_K_M by +18% to +19%.
- `ggml-org/whisper.cpp#4244`: folding decoder self-attention `Q`/`K` scaling into `flash_attn_ext` cut Whisper Decode time by 3.8% to 5.4%. Combined with fused `NORM_MUL_ADD`, batch-N `MUL_MAT_ADD`, and a `Q5_0` MMVQ bypass, total `whisper-bench` time improved 1.23x on `large-v3-turbo-q5_0` and 1.39x on `base.en`.

Every shader change in the harness has to compile cleanly, pass Vulkan validation layers with zero errors and zero NaN/Inf outputs, and match an FP64 CPU reference before timing counts.

Prebuilt Linux and Windows binaries are on the v0.1.0 release page. Profiles from other RDNA 2/3/4, Intel Arc, and handheld GPUs are welcome in `results/leaderboard/`.

## X

Built `vk-evolve`, a small Rust CLI for diagnosing Vulkan setups and profiling `ggml-vulkan` bottlenecks in `llama.cpp` and `whisper.cpp` on AMD, Intel, and handheld GPUs.

On an RX 6800 XT (RDNA 2, RADV), the profiling led to:
- 1.76x to 2.20x faster scalar Flash Attention (+18 to 19% `pp8192`, `llama.cpp#34153`)
- 1.23x to 1.39x faster Whisper decoder end-to-end (`whisper.cpp#4244` + fused norm/add)

Prebuilt Linux and Windows binaries are up, plus a community GPU profile leaderboard if you want to submit an RDNA, Arc, or handheld trace:
https://github.com/AccursedGalaxy/vk-evolve
