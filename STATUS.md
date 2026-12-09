# Status: `vk-evolve`

- state: lab / Option A PR open upstream and awaiting review (`ggml-org/llama.cpp#34153`); Option B Whisper decoder verified (`base.en` Total 1.39x, `large-v3-turbo-q5_0` Total 1.23x); RDNA 2 `llama.cpp` quantized prefill (`mul_mmq`) verified (`pp512` +14.4%, `pp2048` +12.6%, `pp4096` +11.5%, `Q4_K` +16.5%, `Q5_K` +30.2%, `Q6_K` +24.9%, `Q8_0` +13.5%, `IQ4_XS` +10.3%, small-batch `n=16/32` 2.04x-2.20x; 1,516/1,516 CPU-ref tests, 0 Vulkan validation errors)
- summary: Vulkan diagnostics, profiler, and compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` and `llama.cpp`.
- next: Post Show HN and r/LocalLLaMA, check feedback on `ggml-org/llama.cpp#34153` and `ggml-org/whisper.cpp#4244`, and review `notes/pr-llama-prefill-rdna2.md` before opening the upstream `ggml-org/llama.cpp` PR for `results/llama-prefill-rdna2.patch`.
- hooks: none
