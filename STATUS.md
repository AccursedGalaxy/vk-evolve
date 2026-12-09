# STATUS — `vk-evolve`

- **state:** lab / Option A upstreamed (`ggml-org/llama.cpp#34153`); Option B Whisper decoder verified (`base.en` Decode 1.43x / Batchd 1.52x / Total 1.39x; `large-v3-turbo-q5_0` Decode 1.26x / Batchd 1.27x / Total 1.23x; 0 Vulkan validation errors, 14/14 ctest)
- **summary:** Evolutionary compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` first and `llama.cpp` second.
- **next:** Review & commit Option B patches/results (`results/whisper-decoder-*`), check `ggml-org/llama.cpp#34153` CI/review, and decide whether to upstream Option B (`NORM_MUL_ADD` + batch-N `MUL_MAT_ADD` to `llama.cpp`; decoder scale removal to `whisper.cpp`) or start Option C (`vk-evolve` CLI tuner).
- **hooks:** none
