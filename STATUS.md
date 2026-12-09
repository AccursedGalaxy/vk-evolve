# Status: `vk-evolve`

- state: lab / Option A upstreamed (`ggml-org/llama.cpp#34153`); Option B Whisper decoder verified (`base.en` Decode 1.43x / Batchd 1.52x / Total 1.39x; `large-v3-turbo-q5_0` Decode 1.26x / Batchd 1.27x / Total 1.23x; 0 Vulkan validation errors, 14/14 ctest)
- summary: Vulkan diagnostics, profiler, and compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` and `llama.cpp`.
- next: Commit `feat/vk-evolve-cli` (Rust CLI v0.1, leaderboard, and README overhaul), open PR into `main`, and add GitHub Releases workflow for Linux and Windows binaries.
- hooks: none
