# Status: `vk-evolve`

- state: [`llama.cpp` #34153](https://github.com/ggml-org/llama.cpp/pull/34153) merged on 2026-12-19 as [`50e24fd`](https://github.com/ggml-org/llama.cpp/commit/50e24fd01401215f3d090d3dc639d6c242d7de1c). The [original Flash Attention benchmarks](results/llama-flash-attn-rdna2.md) measured 6% to 19% faster prompt processing on the RX 6800 XT.
- Previous results on the RX 6800 XT include the [combined Whisper decoder tests](results/whisper-decoder-results.md) and [quantized prefill](results/llama-prefill-rdna2.md). The prefill report uses `efa8709` for end-to-end throughput and `756aea7` for the earlier operator breakdown.
- next: Tag v0.3.0 once the release PR merges. Both Linux and Windows archives passed the [release rehearsal](https://github.com/AccursedGalaxy/vk-evolve/actions/runs/52784367453) for [#68](https://github.com/AccursedGalaxy/vk-evolve/pull/68) (`8cba9fd`). Track [llama.cpp #36135](https://github.com/ggml-org/llama.cpp/pull/36135) for upstream review. Follow up on offline profile analysis, the Flash Attention check for installed builds and the neutral RX 9070 comparison.
- summary: Vulkan diagnostics and tuning for `whisper.cpp`, `llama.cpp` and [Voxtype dictation](benchmarks/voxtype.md) on consumer GPUs. Voxtype uses a separate VoxASR Vulkan backend.
- dictation next: [Eleven Voxtype replays](results/voxtype-dictation.md) matched stock with a 189 MiB lower peak and zero idle VRAM. Check first-character delivery in everyday apps and test [encoder reuse](benchmarks/voxtype.md) separately on the current VoxASR revision.
- hooks: none
