# CONTEXT — `vk-evolve`

## Goal
Discover measurably faster, correctness-verified `ggml-vulkan` GLSL compute shaders for consumer non-NVIDIA GPUs (AMD RDNA 2/3, Intel Arc, Linux/Windows/handhelds) using evolutionary search (`OpenEvolve` / MAP-Elites) paired with strict hardware benchmarking.

## Target Sequence
1. **Phase 0 — Baseline & Profiling (Current):**
   - Build and profile stock `whisper.cpp` with `ggml-vulkan` on `pegasus`.
   - Measure end-to-end latency and per-op shader timings (encoder conv1d, attention, matmul, buffer/state overhead).
   - Pick the #1 highest-impact bottleneck shader.
2. **Phase 1 — Minimal Verification + Benchmark Harness:**
   - Single-shader compile (`glslc` -> SPIR-V) -> correctness check against CPU reference -> real GPU micro-benchmark loop.
   - Guardrails: strict numeric tolerance, zero validation-layer errors, zero GPU hangs/TDRs, reproducible timing across runs.
3. **Phase 2 — Evolutionary Search (`whisper.cpp` first, `llama.cpp` second):**
   - Evolve candidate shaders on `whisper.cpp`'s top bottleneck.
   - Next target: `llama.cpp` RDNA 2 non-CoopMat (`IQ4`/`Q4_K`/prefill) shaders.
4. **Phase 3 — Upstream & Release:**
   - Clean, human-auditable GLSL diffs + reproducible benchmark tables.
   - Submit upstream PRs to `ggml-org` and publish reusable `vk-evolve` harness for other consumer GPUs.

## Reference Hardware (`pegasus`)
- **CPU:** AMD Ryzen 7 5800X (8c/16t, Zen 3, AVX2/FMA, no AVX-512)
- **GPU:** AMD Radeon RX 6800/6900 series (`PCI 1002:73BF`, Navi 21, RDNA 2 / `gfx1030`, 16 GB VRAM, Wave32, 64 KB LDS, no `VK_KHR_cooperative_matrix`)
- **Driver / OS:** Mesa RADV Vulkan on Arch/Omarchy Linux
- **RAM:** 32 GB DDR4

## Non-Negotiables
- **Baseline before optimization:** Never write or evolve a shader without a saved, reproducible stock baseline.
- **Correctness first:** Every candidate must pass CPU-reference numeric checks and Vulkan validation before its speed score counts.
- **Real workloads only:** Measure on actual `whisper.cpp` / `llama.cpp` tensor shapes, not toy synthetic benchmarks.
