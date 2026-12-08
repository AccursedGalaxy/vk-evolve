# STATUS — `vk-evolve`

- **state:** lab / scaffolded (no code yet)
- **summary:** Evolutionary compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` first and `llama.cpp` second.
- **next:** Run Phase 0 research & hardware baseline — profile stock `whisper.cpp` (Vulkan) on `pegasus` (`gfx1030` + Mesa RADV) to identify the single slowest compute shader and measure exact baseline latency before writing any harness code.
- **hooks:** none
