# vk-evolve

Evolutionary Vulkan compute-shader optimization for `ggml-vulkan` (`whisper.cpp` & `llama.cpp`) on consumer GPUs (AMD RDNA, Intel Arc, handhelds).

> **Status:** Early scaffold — establishing stock baselines and profiling bottlenecks before writing harness code.

## Why
Most automated GPU kernel optimization targets datacenter NVIDIA CUDA or Apple Metal. Consumer Vulkan GPUs — especially AMD RDNA 2 (`gfx1030`, no hardware cooperative matrix support) running `whisper.cpp` and `llama.cpp` via Mesa RADV — still leave significant performance on the table.

`vk-evolve` pairs evolutionary search with strict SPIR-V compilation, CPU-reference correctness verification, and real-hardware micro-benchmarking to discover faster, drop-in `ggml-vulkan` shaders.

## Layout
- `benchmarks/` — Reproducible stock baseline scripts and profiling captures.
- `harnesses/` — Isolated compile -> verify -> benchmark loops per shader target.
- `results/` — Saved baseline vs. evolved benchmark reports and shader diffs.
- `notes/` — Profiling notes, RDNA 2 / Vulkan architecture findings, and upstream PR drafts.

## Roadmap
1. Profile stock `whisper.cpp` (`ggml-vulkan`) on AMD RDNA 2 (`gfx1030`) and record baselines.
2. Build a minimal compile -> verify -> benchmark harness for the top bottleneck shader.
3. Run evolutionary search and validate real end-to-end speedups.
4. Expand to `llama.cpp` non-CoopMat quantized prefill shaders (`Q4_K`, `IQ4`).

<!-- Suggested GitHub topics: vulkan, ggml, ggml-vulkan, whisper-cpp, llama-cpp, amd, rdna2, compute-shaders, glsl, spirv, openevolve -->
