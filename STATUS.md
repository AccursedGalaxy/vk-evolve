# Status: `vk-evolve`

- state: [`llama.cpp` #34153](https://github.com/ggml-org/llama.cpp/pull/34153) merged on 2026-12-19 as [`50e24fd`](https://github.com/ggml-org/llama.cpp/commit/50e24fd01401215f3d090d3dc639d6c242d7de1c). The [original Flash Attention benchmarks](results/llama-flash-attn-rdna2.md) measured 6% to 19% faster prompt processing on the RX 6800 XT.
- Previous results on the RX 6800 XT include the [combined Whisper decoder tests](results/whisper-decoder-results.md) and [quantized prefill](results/llama-prefill-rdna2.md). The prefill report uses `efa8709` for end-to-end throughput and `756aea7` for the earlier operator breakdown.
- summary: Vulkan diagnostics, profiler, and compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` and `llama.cpp`.
- dictation next: Test the experimental [Voxtype benchmark](benchmarks/voxtype.md) on a second AMD GPU and check typing outside Sway and Foot. Track [VoxASR #4](https://github.com/peteonrails/voxasr/pull/4) for the separate encoder change.
- next: Tag v0.3.0 once the release PR merges. Both Linux and Windows archives passed the [release rehearsal](https://github.com/AccursedGalaxy/vk-evolve/actions/runs/52784367453) for [#68](https://github.com/AccursedGalaxy/vk-evolve/pull/68) (`8cba9fd`). Track [llama.cpp #36135](https://github.com/ggml-org/llama.cpp/pull/36135) for upstream review. Follow up on offline profile analysis, the Flash Attention check for installed builds and the neutral RX 9070 comparison.
- hooks: none
