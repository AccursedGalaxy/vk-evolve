# STATUS — `vk-evolve`

- **state:** lab / Option A verified (`llama.cpp` `FLASH_ATTN_EXT` 1.76x–2.20x faster on RDNA 2 for `hsk=64/128` F16 & Q8_0 prefill, 345/345 large-batch tests passing)
- **summary:** Evolutionary compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` first and `llama.cpp` second.
- **next:** Commit & merge `perf/llama-flash-attn-rdna2` (safe GPU runner + `llama.cpp` `hsk=64/128` patch & results), then either open the upstream PR to `ggml-org/llama.cpp` or pivot to Option B (Whisper `ADD` + `MUL_MAT_VEC` decoder) / Option C (`vk-evolve` CLI tuner).
- **hooks:** none
