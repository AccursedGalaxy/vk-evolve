# Context: `vk-evolve`

## Goal

Find faster, correctness-verified `ggml-vulkan` GLSL compute shaders for consumer non-NVIDIA GPUs (AMD RDNA 2/3, Intel Arc, Linux, Windows, and handhelds) using systematic tuning and hardware benchmarking.

## Target sequence

1. Phase 0 (baseline and profiling): build and profile stock `whisper.cpp` with `ggml-vulkan` on `pegasus`, measure end-to-end latency and per-op shader timings, and pick the top bottleneck shader.
2. Phase 1 (verification and benchmark harness): single-shader compile (`glslc` to SPIR-V), CPU-reference correctness check, and GPU micro-benchmark loop with strict numeric tolerance, zero validation-layer errors, and reproducible timing.
3. Phase 2 (tuning): optimize `whisper.cpp` bottlenecks first, then `llama.cpp` RDNA 2 non-CoopMat (`IQ4`, `Q4_K`, prefill) shaders.
4. Phase 3 (upstream and release): ship small, auditable GLSL diffs and benchmark tables upstream to `ggml-org`, and publish the `vk-evolve` CLI for other consumer GPUs.

## Reference hardware (`pegasus`)

- CPU: AMD Ryzen 7 5800X (8c/16t, Zen 3, AVX2/FMA, no AVX-512)
- GPU: AMD Radeon RX 6800 XT (`PCI 1002:73BF`, Navi 21, RDNA 2 / `gfx1030`, 16 GB VRAM, Wave32, 64 KB LDS, no `VK_KHR_cooperative_matrix`)
- Driver / OS: Mesa RADV Vulkan on Arch/Omarchy Linux
- RAM: 32 GB DDR4

## Rules

Always save a reproducible stock baseline before optimizing a shader. Every candidate must pass CPU-reference numeric checks and Vulkan validation before its speed score counts. Measure on real `whisper.cpp` and `llama.cpp` tensor shapes instead of synthetic benchmarks.
