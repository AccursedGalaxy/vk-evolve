# Status: `vk-evolve`

- state: lab / Option A PR open upstream and awaiting review (`ggml-org/llama.cpp#34153`); Option B Whisper decoder verified (`base.en` Total 1.39x, `large-v3-turbo-q5_0` Total 1.23x); RDNA 2 `llama.cpp` quantized prefill (`mul_mmq`) rebased onto `756aea7` via `ggml_vk_amd_large_tile_supported` (`pp512` +14.6%, `pp2048` +12.6%, `pp4096` +11.5%, `Q4_K` +16.5%, `Q5_K` +30.2%, `Q6_K` +24.6%, `Q8_0` +13.4%, `IQ4_XS` +10.3%, `Q4_0` +0.2%, small-batch `n=16/32` 2.04x-2.20x; 1,597/1,597 CPU-ref tests, 0 Vulkan validation errors)
- summary: Vulkan diagnostics, profiler, and compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` and `llama.cpp`.
- next: Post to r/LocalLLaMA (collect multi-GPU leaderboard profiles), watch `ggml-org/llama.cpp#34153` and `ggml-org/whisper.cpp#4244`, and open the upstream `ggml-org/llama.cpp` PR for `results/llama-prefill-rdna2.patch` once `#34153` lands.
- hooks: none
