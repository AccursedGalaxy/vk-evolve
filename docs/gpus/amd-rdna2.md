---
title: "RDNA 2 Vulkan tuning for llama.cpp and Whisper"
description: "Check Linux amdgpu clocks, find the Flash Attention optimization in llama.cpp and test Vulkan prefill, decode and whisper.cpp patches on AMD RDNA 2."
target_repo: "ggml-org/llama.cpp"
backend: "ggml-vulkan"
gpus: ["AMD RX 6800 XT", "AMD RX 6900 XT", "AMD RX 6700 XT", "AMD RX 6600", "Steam Deck", "RDNA 2", "gfx1030"]
driver: "Mesa RADV"
ops: ["FLASH_ATTN_EXT", "MUL_MAT", "MUL_MAT_ID", "MUL_MAT_VEC", "NORM"]
quants: ["Q4_K_M", "Q4_0", "Q5_K", "Q6_K", "Q8_0"]
status: "measured"
---

# Optimizing `llama.cpp` and `whisper.cpp` Vulkan on AMD RDNA 2

AMD RDNA 2 GPUs (`gfx1030` to `gfx1036`, including RX 6600, RX 6700 XT, RX 6800 XT, RX 6900 XT, and Steam Deck) support `VK_KHR_shader_integer_dot_product` (`v_dot4_i32_i8`) and Wave32/64, but do not expose `VK_KHR_cooperative_matrix`. Because stock `ggml-vulkan` tunes its fastest paths around cooperative matrices, RDNA 2 leaves measurable speed on the table in both prompt processing and token generation.

All runtime numbers below were measured on a single AMD Radeon RX 6800 XT (`gfx1030`, Mesa RADV, Linux). Other RDNA 2 cards and Windows AMDVLK are not yet measured.

## 1. Check Linux `amdgpu` `pp_dpm_mclk` and power profile first

Before changing shaders or CLI flags on Linux, check your active `amdgpu` memory clock state and power profile. Under the default `BOOTUP_DEFAULT` (`auto`) profile, short `tg128` decode bursts can sit at lower DPM states or ramp more slowly than locked `COMPUTE` mode, which can skew stock vs. patched numbers if the profile changes between runs.

Inspect your active memory clock and power profile mode:

```bash
cat /sys/class/drm/card*/device/pp_dpm_mclk
cat /sys/class/drm/card*/device/pp_power_profile_mode
```

Look for the `*` marker in `pp_dpm_mclk` while a workload is running. For reproducible benchmarking on Linux, compare stock vs. patched under the same power profile (and confirm decode changes under both `COMPUTE` mode and default `auto` at `d=0` and `d=4096`).

## 2. Verified `llama.cpp` patches for RDNA 2 (RX 6800 XT, Mesa RADV)

Vulkan builds that include [`llama.cpp` commit `50e24fd`](https://github.com/ggml-org/llama.cpp/commit/50e24fd01401215f3d090d3dc639d6c242d7de1c) already have the Flash Attention optimization. Use the original patch only to reproduce the measurements on `de96f03`. The merged version also allows eligible AMD APUs to use Wave32. We haven't measured the effect on Steam Deck.

Every patch below passed `VK_LAYER_KHRONOS_validation` with 0 validation errors, 0 non-finite outputs, and CPU-reference checks.

| Patch | What it changes | Measured RX 6800 XT result | Scope and notes |
| --- | --- | --- | --- |
| [Original Flash Attention patch](../../results/llama-flash-attn-rdna2.patch) ([report](../../results/llama-flash-attn-rdna2.md), [micro-benchmark](../../results/phase2-flash-attn-results.md)) | Wave32 scalar `Q_IN_REGS`, `exp2()`, `fma()` in `flash_attn.comp` | 1.76x to 2.20x `FLASH_ATTN_EXT` op; +6% to +19% end-to-end prompt processing (+18% to +19% at `pp8192`); `tg128` neutral (+0.7% to -0.1%) | Merged upstream in [`ggml-org/llama.cpp#34153`](https://github.com/ggml-org/llama.cpp/pull/34153) |
| [llama-prefill-rdna2.patch](../../results/llama-prefill-rdna2.patch) ([report](../../results/llama-prefill-rdna2.md)) | `128x64` and `128x128` integer-dot `mul_mmq` tiles, bank-conflict-free LDS indexing, `Q5_K`/`Q6_K` `BK_STEP=2`, RDNA 2 `split_k` | +14.4% `pp512`, +12.7% `pp2048`, +11.5% `pp4096` on `Qwen2.5-3B Q4_K_M` (`efa8709`); `tg128` neutral (-0.1%) | Base `efa8709`. `ggml_vk_amd_large_tile_supported` covers all discrete non-GCN AMD GPUs with `integer_dot_product` and without `coopmat_support` (not only RX 6800 XT), and `mul_mmq.comp` indexing is shared across integer-dot devices; `Q4_0` stays on `64x64` |
| [llama-moe-rdna2.patch](../../results/llama-moe-rdna2.patch) ([report](../../results/llama-moe-rdna2.md)) | `MUL_MAT_ID` `BK_STEP=4`, strided LDS indexing, `AMD_RDNA2`-only `128x64` `mmqid` tile | `OLMoE-1B-7B Q4_K_M` (`COMPUTE` clocks): +9.10% `pp512` and +7.84% `pp2048` (`d=0`); +4.72% `pp512` and +5.41% `pp2048` (`d=4096`); `MUL_MAT_ID` op -12.0% (`q4_K` -20.9%); `tg128` neutral | Base `efa8709`. Standalone patch; does not stack directly on top of `llama-prefill-rdna2.patch` |
| [llama-tg128-rdna2.patch](../../results/llama-tg128-rdna2.patch) ([report](../../results/llama-tg128-rdna2.md)) | `AMD_RDNA2`-only `DMMV_WG_SIZE_LARGE` (`m <= 4096 && k >= 4096`) and float-dequant preference (`n == 1`, `k < 4096` or `Q4_K`) | `Q4_K_M`: +5.51% to +5.88% (`COMPUTE`), +4.96% to +5.29% (`auto`); `Q4_0`: +5.66% to +6.00% (`auto`); `Q8_0`: +1.80% to +1.89% (`auto`); `OLMoE` `tg128`: +1.93% (`d=0`) / +1.12% (`d=4096`) | Base `efa8709`. Strictly gated to `AMD_RDNA2`; zero effect on other architectures |

The [stock decode profile](../../results/llama-tg128-baseline-rdna2.md) shows where the RX 6800 XT spends time generating tokens and how memory clocks affect the results.

### Apply and test a patch on stock `llama.cpp`

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout efa8709
curl -sLO https://raw.githubusercontent.com/AccursedGalaxy/vk-evolve/main/results/llama-tg128-rdna2.patch
git apply --check llama-tg128-rdna2.patch && git apply llama-tg128-rdna2.patch
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-bench -j
./build/bin/llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1
```

## 3. Verified `whisper.cpp` decoder patches (RX 6800 XT, Mesa RADV)

The [combined decoder tests](../../results/whisper-decoder-results.md) measured the patches together. Use the individual results below when choosing a single patch.

Isolated measurements under locked `COMPUTE` clocks on `base.en` and `large-v3-turbo-q5_0` ([split report](../../results/whisper-decoder-split.md), [Phase 0 stock baseline](../../results/phase0-whisper-baseline.md)):

- [whisper-decoder-graph-scale.patch](../../results/whisper-decoder-graph-scale.patch): folds `Q`/`K` scale into `flash_attn_ext` (-2.8% to -5.4% decode and batched decode; open upstream as [`ggml-org/whisper.cpp#4244`](https://github.com/ggml-org/whisper.cpp/pull/4244)).
- [whisper-norm-mul-add.patch](../../results/whisper-norm-mul-add.patch): fuses `NORM + MUL (+ ADD)` with 1D broadcast bias (`whisper-bench` Total -14.1% on `base.en`, -8.3% on `large-v3-turbo-q5_0`; Decode -17.2% / -12.7%).
- [whisper-batch-n-mul-mat-add.patch](../../results/whisper-batch-n-mul-mat-add.patch): extends `mul_mat_vec` bias and residual fusion to small batches (`whisper-bench` Batchd -7.8% on `base.en`, -6.4% on `large-v3-turbo-q5_0`).

## 4. Help verify other RDNA 2 GPUs

If you own an RX 6600, RX 6700 XT, RX 6900 XT, or Steam Deck (Linux or Windows), run the stock benchmark below and paste the JSON into the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml):

```bash
llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 -o json > bench.json
```
