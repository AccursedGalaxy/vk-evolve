# Status: `vk-evolve`

- state: [`llama.cpp` #34153](https://github.com/ggml-org/llama.cpp/pull/34153) merged on 2026-12-19 as [`50e24fd`](https://github.com/ggml-org/llama.cpp/commit/50e24fd01401215f3d090d3dc639d6c242d7de1c). The [original Flash Attention benchmarks](results/llama-flash-attn-rdna2.md) measured 6% to 19% faster prompt processing on the RX 6800 XT.
- Previous results on the RX 6800 XT include the [combined Whisper decoder tests](results/whisper-decoder-results.md) and [quantized prefill](results/llama-prefill-rdna2.md). The prefill report uses `efa8709` for end-to-end throughput and `756aea7` for the earlier operator breakdown.
- summary: Vulkan diagnostics, profiler, and compute-shader tuner for `ggml-vulkan` on consumer GPUs (starting with AMD RDNA 2 / `gfx1030`), targeting `whisper.cpp` and `llama.cpp`.
- next: Revalidate the [RDNA 2 quantized prefill patch](results/llama-prefill-rdna2.md) against current `llama.cpp` before proposing it upstream. On Arc, check whether the [B580 Q4_K bottleneck](docs/gpus/intel-arc-and-apus.md#arc-b580-on-windows) persists on a current build. Wait for RX 7900 XTX measurements on #15 before extending the shader work.
- hooks: none
