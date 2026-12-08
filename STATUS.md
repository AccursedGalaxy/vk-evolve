# STATUS — `vk-evolve`

- **state:** lab / Phase 2 complete (`flash_attn` 2.21x standalone, 1.83x end-to-end in `whisper.cpp`)
- **summary:** Evolutionary compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` first and `llama.cpp` second.
- **next:** Push & squash-merge PR #3 (`perf/phase2-flash-attn`), then either upstream the `flash_attn.comp` + RDNA 2 tuning PR to `ggml-org/llama.cpp` or start `llama.cpp` RDNA 2 non-CoopMat `flash_attn` (`hsk=128`) / `mul_mm` (`Q4_K`/`IQ4`) optimization.
- **hooks:** none
