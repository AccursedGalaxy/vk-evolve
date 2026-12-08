# STATUS — `vk-evolve`

- **state:** lab / Phase 1 complete (standalone flash_attn harness verified)
- **summary:** Evolutionary compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` first and `llama.cpp` second.
- **next:** Push & squash-merge PR #2 (`feat/phase1-flash-attn-harness`), then start Phase 2 — sweep spec constants (`--shmem-staging`, `--limit-shmem`, `--sg 32/64`, `--br`, `--bc`, `--wg`) and evolve `flash_attn.comp` against the `1569 us` (`7.34 TFLOPS/s`) stock baseline.
- **hooks:** none
