# STATUS — `vk-evolve`

- **state:** lab / Phase 1 complete (standalone flash_attn harness verified)
- **summary:** Evolutionary compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` first and `llama.cpp` second.
- **next:** Phase 2 — sweep & evolve `flash_attn.comp` (LDS K/V staging vs. 26 KB dummy shmem, Wave32 vs. Wave64, Br/Bc/WorkGroupSize, register pressure) against the `1569 us` (`7.34 TFLOPS/s`) stock baseline, then verify winners end-to-end in `whisper.cpp`.
- **hooks:** none
