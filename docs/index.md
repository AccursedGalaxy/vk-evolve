---
title: "ggml-vulkan profiling, GPU guides & patches"
description: "Vulkan diagnostics, GGML_VK_PERF_LOGGER profiling guides, and hardware-verified compute shader patches for llama.cpp and whisper.cpp on AMD Radeon, Intel Arc, and handheld GPUs."
---

# Vulkan shader tuning for consumer AMD & Intel GPUs

`vk-evolve` provides Vulkan capability diagnostics, profiling guides, and verified compute shader patches for `ggml-vulkan` on `llama.cpp` and `whisper.cpp`.

<dl class="rows">
  <div><dt>Reference hardware</dt><dd>AMD RX 6800 XT (<code>gfx1030</code>, Mesa RADV)</dd></div>
  <div><dt>Verification bar</dt><dd>0 Vulkan validation errors · CPU-ref pass</dd></div>
  <div><dt>Merged upstream</dt><dd><a href="https://github.com/ggml-org/llama.cpp/pull/34153">llama.cpp #34153</a> · Wave32 Flash Attention (Dec 19, 2026, <a href="https://github.com/ggml-org/llama.cpp/commit/50e24fd01401215f3d090d3dc639d6c242d7de1c"><code>50e24fd</code></a>)</dd></div>
  <div><dt>Open upstream</dt><dd><a href="https://github.com/ggml-org/llama.cpp/pull/36135">llama.cpp #36135</a> · Quantized prefill<br><a href="https://github.com/ggml-org/whisper.cpp/pull/4244">whisper.cpp #4244</a> · Decoder scaling</dd></div>
</dl>

<p class="note">Cross-GPU note: in <a href="../results/llama-rdna4-ab.html">independent RX 9070 (RDNA 4) tests</a>, five <code>llama.cpp</code> patches passed CPU-reference checks with no repeatable end-to-end speedup (several workloads skipped the modified paths, and the RDNA 2 decode patch was excluded). Builds containing <code>50e24fd</code> already include the Flash Attention optimization.</p>

## Measured patches

The chart shows RX 6800 XT results on Mesa RADV. Bars use a fixed 0 to 20% scale. Where a result is a range, the solid part is the lowest measured change and the lighter part extends to the highest.

<div class="results">
  <h3>llama.cpp <span>end-to-end throughput, higher is better</span></h3>
  <div class="m axis" aria-hidden="true"><span class="m-label"></span><span class="scale"><span style="left:0">0</span><span style="left:25%">5</span><span style="left:50%">10</span><span style="left:75%">15</span><span style="left:100%">20%</span></span><span></span></div>
  <div class="patch">
    <div class="patch-head"><h4>Flash Attention</h4><span class="links"><a href="https://github.com/ggml-org/llama.cpp/pull/34153">Merged #34153</a><a href="../results/llama-flash-attn-rdna2.html">Report</a><a href="../results/llama-flash-attn-rdna2.patch">Original patch</a></span></div>
    <p class="how">We tested the original Wave32 patch against <code>de96f03</code> with Qwen2.5-3B Instruct <code>Q4_K_M</code> and <code>f16</code> or <code>q8_0</code> KV caches.</p>
    <div class="m"><span class="m-label"><code>pp2048</code></span><span class="bar" style="--lo:6.0;--hi:7.5"></span><span class="m-value">+6.0 to +7.5%</span></div>
    <div class="m"><span class="m-label"><code>pp4096</code></span><span class="bar" style="--lo:11.4;--hi:11.8"></span><span class="m-value">+11.4 to +11.8%</span></div>
    <div class="m"><span class="m-label"><code>pp8192</code></span><span class="bar" style="--lo:18.2;--hi:19.1"></span><span class="m-value">+18.2 to +19.1%</span></div>
    <div class="m"><span class="m-label"><code>tg128</code></span><span></span><span class="m-value">neutral</span></div>
  </div>
  <div class="patch">
    <div class="patch-head"><h4>Quantized prefill</h4><span class="links"><a href="https://github.com/ggml-org/llama.cpp/pull/36135">PR #36135</a><a href="../results/llama-prefill-rdna2.html">Report</a><a href="../results/llama-prefill-rdna2.patch">Patch</a></span></div>
    <p class="how"><code>mul_mmq</code> 128×64/128×128 tiles, strided LDS, <code>Q5_K</code>/<code>Q6_K</code> <code>BK_STEP=2</code>, <code>split_k</code></p>
    <div class="m"><span class="m-label"><code>pp512</code></span><span class="bar" style="--lo:14.4;--hi:14.4"></span><span class="m-value">+14.4%</span></div>
    <div class="m"><span class="m-label"><code>pp2048</code></span><span class="bar" style="--lo:12.7;--hi:12.7"></span><span class="m-value">+12.7%</span></div>
    <div class="m"><span class="m-label"><code>pp4096</code></span><span class="bar" style="--lo:11.5;--hi:11.5"></span><span class="m-value">+11.5%</span></div>
    <div class="m"><span class="m-label"><code>tg128</code></span><span></span><span class="m-value">neutral</span></div>
  </div>
  <div class="patch">
    <div class="patch-head"><h4>MoE prefill</h4><span class="links"><a href="../results/llama-moe-rdna2.html">Report</a><a href="../results/llama-moe-rdna2.patch">Patch</a></span></div>
    <p class="how"><code>MUL_MAT_ID</code> <code>BK_STEP=4</code>, strided LDS, <code>AMD_RDNA2</code> 128×64 <code>mmqid</code> tile. OLMoE, <code>COMPUTE</code> clocks.</p>
    <div class="m"><span class="m-label"><code>pp2048</code>, <code>d=0</code></span><span class="bar" style="--lo:7.84;--hi:7.84"></span><span class="m-value">+7.84%</span></div>
    <div class="m"><span class="m-label"><code>pp2048</code>, <code>d=4096</code></span><span class="bar" style="--lo:5.41;--hi:5.41"></span><span class="m-value">+5.41%</span></div>
  </div>
  <div class="patch">
    <div class="patch-head"><h4>Decode (<code>tg128</code>)</h4><span class="links"><a href="../results/llama-tg128-rdna2.html">Report</a><a href="../results/llama-tg128-rdna2.patch">Patch</a></span></div>
    <p class="how"><code>AMD_RDNA2</code>-only <code>DMMV_WG_SIZE_LARGE</code> + float-dequant cutoff</p>
    <div class="m"><span class="m-label"><code>Q4_K_M</code> and <code>Q4_0</code></span><span class="bar" style="--lo:4.96;--hi:6.0"></span><span class="m-value">+4.96 to +6.00%</span></div>
    <div class="m"><span class="m-label"><code>Q8_0</code></span><span class="bar" style="--lo:1.8;--hi:1.89"></span><span class="m-value">+1.80 to +1.89%</span></div>
  </div>
  <h3>whisper.cpp <span>runtime, lower is better</span></h3>
  <div class="m axis" aria-hidden="true"><span class="m-label"></span><span class="scale"><span style="left:0">0</span><span style="left:25%">-5</span><span style="left:50%">-10</span><span style="left:75%">-15</span><span style="left:100%">-20%</span></span><span></span></div>
  <div class="patch">
    <div class="patch-head"><h4>Scale fold</h4><span class="links"><a href="https://github.com/ggml-org/whisper.cpp/pull/4244">PR #4244</a><a href="../results/whisper-decoder-graph-scale.patch">Patch</a></span></div>
    <p class="how">Fold Q/K scale into <code>flash_attn_ext</code>. Approximate figures.</p>
    <div class="m"><span class="m-label">Decode and batched decode</span><span class="bar" style="--lo:2.8;--hi:5.4"></span><span class="m-value">-2.8 to -5.4%</span></div>
  </div>
  <div class="patch">
    <div class="patch-head"><h4>Fused <code>NORM_MUL_ADD</code></h4><span class="links"><a href="../results/whisper-decoder-split.html">Split report</a><a href="../results/whisper-norm-mul-add.patch">Patch</a></span></div>
    <p class="how">Fuse <code>NORM + MUL (+ ADD)</code> with 1D broadcast bias. <code>whisper-bench</code> and <code>whisper-cli</code> totals for this patch alone, <code>COMPUTE</code> clocks.</p>
    <div class="m"><span class="m-label">bench, <code>base.en</code></span><span class="bar" style="--lo:14.1;--hi:14.1"></span><span class="m-value">-14.1%</span></div>
    <div class="m"><span class="m-label">bench, <code>large-v3-turbo-q5_0</code></span><span class="bar" style="--lo:8.3;--hi:8.3"></span><span class="m-value">-8.3%</span></div>
    <div class="m"><span class="m-label">cli, <code>base.en</code></span><span class="bar" style="--lo:3.4;--hi:3.4"></span><span class="m-value">-3.4%</span></div>
    <div class="m"><span class="m-label">cli, <code>large-v3-turbo-q5_0</code></span><span class="bar" style="--lo:1.8;--hi:1.8"></span><span class="m-value">-1.8%</span></div>
  </div>
  <div class="patch">
    <div class="patch-head"><h4>Batch-N <code>MUL_MAT_ADD</code></h4><span class="links"><a href="../results/whisper-decoder-split.html">Split report</a><a href="../results/whisper-batch-n-mul-mat-add.patch">Patch</a></span></div>
    <p class="how">Extend <code>mul_mat_vec</code> bias and residual fusion to small batches (<code>ne[1] &lt;= max_cols</code>), <code>COMPUTE</code> clocks.</p>
    <div class="m"><span class="m-label">bench Batchd, <code>base.en</code></span><span class="bar" style="--lo:7.8;--hi:7.8"></span><span class="m-value">-7.8%</span></div>
    <div class="m"><span class="m-label">bench Batchd, <code>large-v3-turbo-q5_0</code></span><span class="bar" style="--lo:6.4;--hi:6.4"></span><span class="m-value">-6.4%</span></div>
    <div class="m"><span class="m-label">cli Batchd, <code>base.en</code></span><span class="bar" style="--lo:5.4;--hi:5.4"></span><span class="m-value">-5.4%</span></div>
    <div class="m"><span class="m-label">cli Batchd, <code>large-v3-turbo-q5_0</code></span><span class="bar" style="--lo:5.0;--hi:5.0"></span><span class="m-value">-5.0%</span></div>
  </div>
  <h3>Operator level <span>single-op timing, not end-to-end</span></h3>
  <div class="patch">
    <div class="patch-head"><h4>llama.cpp scalar <code>bf16</code></h4><span class="links"><a href="../results/llama-bf16-scalar.html">Report</a><a href="../results/llama-bf16-scalar.patch">Patch</a></span></div>
    <p class="how"><code>BK=32</code>, <code>FLOAT_TYPEV4</code>, direct <code>matmul_bf16_f32</code>, <code>-O</code>. Removes <code>f32→bf16</code> truncation.</p>
    <div class="m"><span class="m-label">Large-K <code>MUL_MAT</code> shapes</span><span></span><span class="m-value">1.13x to 1.40x</span></div>
  </div>
</div>

<p class="note">Earlier baselines: <a href="../results/phase0-whisper-baseline.html">Phase 0 whisper.cpp baseline</a> · <a href="../results/phase2-flash-attn-results.html">Phase 2 flash_attn micro-benchmark</a>.</p>

## Guides & hardware notes

<ul class="rows">
  <li><a href="./troubleshooting-slow-vulkan.md">Troubleshooting slow Vulkan</a><span>Fix BAR1/ReBAR limits, software fallbacks, Linux <code>amdgpu</code> clock traps, Arc A770 4K context drops, and RDNA 3 <code>bf16</code> gaps.</span></li>
  <li><a href="./ggml-vulkan-profiling.md">Profiling handbook</a><span><code>GGML_VK_PERF_LOGGER=1</code> workflow, mapping slow ops to <code>vulkan-shaders/*.comp</code>, <code>RADV_DEBUG=shaderstats</code>, and <code>spirv-val</code>.</span></li>
  <li><a href="./gpus/amd-rdna2.md">AMD RDNA 2</a><span>RX 6600 to 6900 XT and Steam Deck. Wave32 scalar patches, <code>amdgpu</code> clock traps, and verification steps.</span></li>
  <li><a href="./gpus/amd-rdna3.md">AMD RDNA 3</a><span>RX 7600 to 7900 XTX. <code>bf16</code> vs. ROCm WMMA audit (<code>RADV_EXPERIMENTAL=bfloat16</code> on Mesa 26.1+) and <code>Q6_K</code> coopmat A/B kit.</span></li>
  <li><a href="./gpus/intel-arc-and-apus.md">Intel Arc &amp; AMD APUs</a><span>Arc A770 / B580 and Radeon 780M / 890M / Strix Halo. ReBAR / BAR1 checks, Windows A770/B580 profiles, and stock benchmark commands.</span></li>
  <li><a href="../results/leaderboard/README.md">GPU leaderboard</a><span>Community stock <code>llama-bench</code> and per-op <code>GGML_VK_PERF_LOGGER=1</code> baselines.</span></li>
</ul>

## Use with a coding agent

Install the reusable skill for Claude Code, Codex, OpenCode, or Antigravity:

<pre class="cmd"><code><span>npx skills add</span> <span>AccursedGalaxy/vk-evolve</span></code></pre>

Or point your agent at the repo with the [machine-readable index](../llms.txt) and [patch manifest](https://raw.githubusercontent.com/AccursedGalaxy/vk-evolve/main/patches/manifest.json). The `vk-evolve` CLI (`doctor`, `recommend`, `bench`, `profile`) prints structured JSON and checks local patch compatibility against your Git checkout.

## Help test on your GPU

You don't need to install anything from this repo. Any AMD, Intel Arc, or handheld GPU helps. Most needed right now: **AMD RX 7900 XTX / RDNA 3**, **Steam Deck / ROG Ally**, and **AMD Radeon 780M / 890M / Strix Halo**.

<ol class="steps">
  <li>Download a Vulkan build from <a href="https://github.com/ggml-org/llama.cpp/releases">llama.cpp Releases</a> and the model <a href="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf"><code>qwen2.5-3b-instruct-q4_k_m.gguf</code></a> (1.96 GiB).</li>
  <li>Run stock <code>llama-bench</code>:
<pre class="cmd"><code><span>llama-bench</span> <span>-m qwen2.5-3b-instruct-q4_k_m.gguf</span> <span>-fa 1</span> <span>-p 512,2048</span> <span>-n 128</span> <span>-d 0,4096</span> <span>-r 3</span> <span>--delay 1</span> <span>-o json</span> <span>&gt; bench.json</span></code></pre></li>
  <li>Attach <code>bench.json</code> to a <a href="https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml">benchmark submission issue</a>.</li>
</ol>

Optional prebuilt Linux and Windows binaries for the `vk-evolve` CLI (`doctor`, `recommend`, `bench`, `profile`) are on [GitHub Releases](https://github.com/AccursedGalaxy/vk-evolve/releases).
