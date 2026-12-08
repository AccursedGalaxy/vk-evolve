# STATUS — `vk-evolve`

- **state:** lab / Option A end-to-end verified (`llama-bench` on Qwen2.5-3B Q4_K_M: +11.4–11.8% at `pp4096`, +18.2–19.1% at `pp8192` for F16 & Q8_0 KV; `FLASH_ATTN_EXT` 1.76x–2.20x; 345/345 tests passing; `Q_IN_REGS` guard tightened for upstream)
- **summary:** Evolutionary compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` first and `llama.cpp` second.
- **next:** Commit the `llama-bench` results + `Q_IN_REGS` patch update, then submit the upstream PR to `ggml-org/llama.cpp` (with Robin's approval) or pivot to Option B Whisper decoder / Option C `vk-evolve` CLI tuner.
- **hooks:** none
