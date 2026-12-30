---
name: vk-evolve
description: |
  Diagnose, profile, and optimize ggml-vulkan compute performance in llama.cpp and whisper.cpp (plus ggml-vulkan integration targets like LM Studio, Ollama, and stable-diffusion.cpp) on consumer AMD Radeon (RDNA 2, RDNA 3, RDNA 4, RX 6800 XT, RX 7900 XTX, Radeon 780M, 890M, Strix Halo, Steam Deck) and Intel Arc (A770, B580) GPUs.
  Use when users ask to speed up ggml-vulkan inference, debug slow prompt processing or tg128 decode, run vk-evolve doctor/recommend/profile/bench, interpret GGML_VK_PERF_LOGGER=1 output, check Linux amdgpu pp_dpm_mclk and COMPUTE vs auto power profiles, inspect RADV_DEBUG=shaderstats, or validate ggml-vulkan shaders with glslc, spirv-val, and VK_LAYER_KHRONOS_validation.
license: MIT
---

# `vk-evolve`: `ggml-vulkan` profiling and speedup workflow

Use this workflow when a user asks to profile or speed up `ggml-vulkan` inference in `llama.cpp` or `whisper.cpp` (or `ggml-vulkan` integration targets like LM Studio, Ollama, and `stable-diffusion.cpp`) on consumer AMD, Intel, or handheld/APU GPUs. Prefer stock `llama.cpp` or `whisper.cpp` commands if the user does not have `vk-evolve` installed.

Check `vk-evolve --version` and `vk-evolve recommend --help` first. Use a matching v0.3.0 or newer release, or run `cargo build --release --locked` in the vk-evolve repo and use the binary under `target/release`. If only v0.2.1 is available, use stock commands and the manifest. Report the version gap.

## 1. Probe hardware and match verified patches (`doctor` -> `recommend`)

Start with ground-truth Vulkan capabilities and the embedded patch registry (`patches/manifest.json`), filtering to the target runtime (`--repo llama.cpp` or `--repo whisper.cpp`):

```bash
vk-evolve doctor --json
vk-evolve recommend --repo llama.cpp --checkout <llama.cpp-root> --json
```

(If `vk-evolve` is not installed, run `vulkaninfo --summary` and fetch `https://raw.githubusercontent.com/AccursedGalaxy/vk-evolve/main/patches/manifest.json`.)

Check these environment traps before touching flags or shaders:

- Software fallbacks (`llvmpipe`, `swiftshader`, or Microsoft `Dozen`): install the native vendor ICD or select the hardware GPU with `GGML_VK_VISIBLE_DEVICES`.
- Small host-visible VRAM window (`bar1_trap: true`): enable Above 4G Decoding and ReBAR in BIOS, or test `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1`.
- AMD RDNA 3 on Mesa RADV without `VK_KHR_shader_bfloat16`: on Mesa 26.1+, test `RADV_EXPERIMENTAL=bfloat16` if hardware `bf16` precision fits the workload.
- AMD Linux (`amdgpu`) power profiles: default `auto` can leave VRAM clocks low during short `tg128` bursts. Check `/sys/class/drm/card*/device/pp_dpm_mclk` and `pp_power_profile_mode`, compare stock vs. patched on the same profile, and verify decode gains under both `COMPUTE` and `auto` at `d=0` and `d=4096`.

Point `--checkout` at the user's Git root. Without a checkout, treat results as unverified GPU matches. Skip `skipped_patches`, including likely already applied changes. For a manual check, run `git -C <source-root> apply --check <absolute-patch-path>` and check the reverse direction if it fails. Stop if no patch applies. Never switch the user's checkout to a registry base. Keep their installed build as a control, especially at the context depth they use. A port needs fresh measurements even when its original patch was fast.

Review `merged_upstream` in the `recommend` output so you do not re-apply patches that are already in current builds (such as `llama.cpp` #34153 / `50e24fd`). Check `verification` (`hardware_verified`, `correctness_only` or `static_only`) and `conflicts_with` before applying any patch.

## 2. Profile per-op bottlenecks (`profile`)

Capture per-dispatch GPU timings on the user's real model:

```bash
GGML_VK_PERF_LOGGER=1 llama-bench \
  -m <model>.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 1 --delay 1 \
  2>&1 | tee vk-perf.log

vk-evolve profile --log vk-perf.log --json
vk-evolve recommend --repo llama.cpp --checkout <llama.cpp-root> --profile-log vk-perf.log --json
```

Passing `--profile-log` to `recommend` matches op signatures (weight type and batch size `n=1` vs. `n>1`) and ranks applicable patches by the share of logged GPU time spent in matching ops. Map remaining slow ops to their `ggml-vulkan` shaders:

- `FLASH_ATTN_EXT`: `flash_attn.comp` (scalar / RDNA 2), `flash_attn_cm1.comp` (coopmat1 / RDNA 3 / Arc), `flash_attn_cm2.comp`
- `MUL_MAT` (`n > 1`, prefill): `mul_mmq.comp` (integer-dot), `mul_mmq_cm1.comp` (coopmat1), `mul_mm.comp` (float / `bf16`)
- `MUL_MAT` (`n == 1`, decode): `mul_mat_vec_q.comp` (MMVQ), `mul_mat_vec.comp` (float dequant)
- `MUL_MAT_ID` (MoE): `mul_mmq.comp` (`MUL_MAT_ID`), `mul_mat_vec_q.comp`
- `NORM`, `MUL`, `ADD` (`whisper.cpp` decoder): `norm.comp`, `mul.comp`, `add.comp`

On Mesa RADV, inspect register pressure and spills with `RADV_DEBUG=shaderstats`.

## 3. Validate and A/B test every patch safely

Never report a speedup without correctness proof and a matched baseline:

1. Check static SPIR-V compilation when shaders change (`glslc` and `spirv-val`, 0 errors across affected variants).
2. Run targeted `test-backend-ops test` with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` (`val_errors=0`, `non_finite=0`, CPU-reference pass). Use narrow `-o <OP>` and `-p '<regex>'` filters; avoid `test-backend-ops perf` or `grad` on GPUs prone to transient power-spike shutdowns.
3. Run back-to-back A/B benchmarks using stock and patched binaries built from the exact same source commit, on the same model file and clock profile:
   ```bash
   vk-evolve bench \
     --llama-bench ./stock-<base>/llama-bench \
     --compare ./patched-<base>/llama-bench \
     --model <model>.gguf
   ```
   (Do not omit `--llama-bench`: the default cached binary is pinned `b13132`, which may differ from the installed revision. Preserve any local GPU safety wrapper such as `./benchmarks/safe_gpu_run.sh`.)
4. Keep operator-level speedups separate from end-to-end throughput gains, and report regressions or within-noise results plainly.

## 4. Optional community report submission

If the user wants to share baseline numbers for an under-tested GPU (AMD RX 6000/7000/9000, Intel Arc, Steam Deck, ROG Ally, Strix Halo):

```bash
vk-evolve bench --export my-gpu.json
```

The user can paste the JSON into the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml) or open a PR under `results/leaderboard/`.
