# STATUS — `vk-evolve`

- **state:** lab / Phase 0 complete (stock baseline & bottleneck identified)
- **summary:** Evolutionary compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` first and `llama.cpp` second.
- **next:** Phase 1 — install `vulkan-validation-layers` and build the isolated compile (`glslc`) -> CPU-reference correctness -> GPU micro-benchmark harness for `flash_attn.comp` (`hsk=64, nh=20, Q=1500, KV=1500`).
- **hooks:** none
