# Vulkan patch checks on llama.cpp 2a9fb59

The [quantized prefill port](../patches/llama.cpp/2a9fb59/llama-prefill-rdna2.patch) improved prompt throughput by **10.2% to 14.0%** on one RX 6800 XT. Token generation was slightly slower on average. These results cover Qwen2.5-3B Instruct Q4_K_M on this revision only.

All seven [ports](../patches/llama.cpp/2a9fb59) passed `git apply --check` and built separately on Linux. Start each test with a clean copy of the same upstream revision. The dense and MoE patches overlap. The two RDNA 3 patches are alternatives.

## End-to-end throughput

Both columns show mean tokens per second over the two run orders, three repetitions per order. The order columns give the percentage change relative to stock in each run. A depth of 4,096 means the context already held that many tokens.

| Test | Depth | Stock | Patched | Change | Stock first | Patched first |
|---|---:|---:|---:|---:|---:|---:|
| pp512 | 0 | 3,736.6 | 4,261.0 | +14.0% | +12.9% | +15.2% |
| pp2048 | 0 | 3,522.0 | 3,992.7 | +13.4% | +13.1% | +13.6% |
| tg128 | 0 | 191.9 | 191.3 | −0.3% | +0.1% | −0.7% |
| pp512 | 4,096 | 2,914.6 | 3,213.1 | +10.2% | +10.5% | +10.0% |
| pp2048 | 4,096 | 2,795.6 | 3,079.5 | +10.2% | +10.0% | +10.3% |
| tg128 | 4,096 | 175.3 | 174.0 | −0.8% | 0.0% | −1.5% |

The prompt gain held in both orders. At depth 0 the decode change reversed direction. At depth 4,096 both orders were slightly slower and the largest relative sample standard deviation was 3.1%. No decode benefit is established. Only automatic clocks were tested.

## Coverage and limits

| Port | Checks on this revision |
|---|---|
| Dense prefill | Four Vulkan CPU-reference cases per build, validation-layer smoke tests and both benchmark orders. The large integer-dot tile targets discrete RDNA 2. Shared indexing and Q5_K/Q6_K step changes reach other scalar integer-dot paths. |
| MoE | One Q4_K expert case and an OLMoE Q4_K_M smoke test. The larger tile targets RDNA 2. The shader changes also affect other scalar integer-dot devices and dense paths. |
| Decode | Two single-token Q4_K/Q5_K cases and a Qwen smoke test. The workgroup and dequantization heuristics target RDNA 2. |
| Scalar BF16 | Two BF16 by F32 cases and a Qwen smoke test. Only the operator tests exercised BF16 directly. Shared memory accounting includes the 32-wide scalar tile, including fallback on cooperative matrix devices. |
| RDNA 3 A and B | Static checks only. The shared loop also affects Q3_K and NVFP4. B selects a larger K-quant tile on RDNA 3. Check register pressure and spills before adoption. |
| Arc A770 | Static checks only. The Windows driver and device gate restricts staging to masked 512-row scalar attention with F16 KV. No Windows dispatch or performance measurement. |

The CPU-reference tests passed with the Khronos validation layer active. The logs showed no validation errors or non-finite results. The short model runs check execution. Only the dense prefill port has paired performance data.

For static checks, the build generated shader recipes in `ggml-vulkan-shader-variants.cpp`. Each recipe supplies the source filename, SPIR-V version flag and macro definitions. We compiled the affected recipes with `glslc`, ran `spirv-val` and compared `spirv-dis` output with stock. All passed. Each dense and MoE build changed 240 scalar integer-dot variants. Each RDNA 3 build changed 12 two-scale variants. BF16 changed 30 scalar variants and added 18. The 14 scalar attention variants were unchanged, as expected for a dispatch change. The decode change is in host code.

## Environment

- Linux x86-64, RX 6800 XT (Navi 21), Mesa RADV 26.3.1-arch1.3, Vulkan 1.4.363.
- [llama.cpp 2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5](https://github.com/ggml-org/llama.cpp/commit/2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5), Release builds with `GGML_VULKAN=ON`. Both sides linked the same system Shaderc library through a local CMake override. Benchmark driver at vk-evolve `575b03c`.
- Qwen2.5-3B Instruct Q4_K_M, SHA-256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`. Flash Attention enabled, F16 K/V, batch 2,048 and microbatch 512.
- Prefill patch SHA-256 `3875c90e041e4ef4ddb5264a4b7a7c171dbe013a2f4faa7205bc5706c82042f5`.
- amdgpu `auto / BOOTUP_DEFAULT`. Sampled `pp_dpm_mclk` states were 96, 456, 673 and 1,000 MHz in both orders. GPU junction peaked at 91 °C. Throttle flags appeared in 9 of 30 diagnostic samples in each order. The exact gain may vary.

## Reproduction

Use separate binary directories for each build. Set `MODEL` to the GGUF path, `STOCK` and `PATCHED` to the stock and dense prefill binary directories, and `MOE`, `TG` and `BF` to the other three binary directories. The commands below run from the vk-evolve checkout. Each binary must load its own libraries.

```bash
export GGML_VK_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
guard=./benchmarks/safe_gpu_run.sh
check_case() {
    LD_LIBRARY_PATH="$1" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LOADER_DEBUG=layer \
        "$guard" --timeout 90 --cooldown 3 -- "$1/test-backend-ops" test -b Vulkan0 -o "$2" -p "$3"
}
smoke_model() {
    LD_LIBRARY_PATH="$1" VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LOADER_DEBUG=layer \
        "$guard" --timeout 90 --cooldown 3 -- "$1/llama-bench" -m "$2" -fa 1 -p 512 -n 16 -r 1 --delay 1 -o json
}
smoke_model "$STOCK" "$MODEL"
for bin in "$STOCK" "$PATCHED"; do
    check_case "$bin" MUL_MAT 'type_a=q4_K,type_b=f32,m=3968,n=512,k=1024,bs=\[1,1\]'
    check_case "$bin" MUL_MAT 'type_a=q4_K,type_b=f32,m=128,n=256,k=4096,bs=\[1,1\]'
    check_case "$bin" MUL_MAT 'type_a=(q5_K|q6_K),type_b=f32,m=1,n=64,k=256,bs=\[1,1\]'
done
smoke_model "$PATCHED" "$MODEL"
```

Review the validation results, device selection and thermal readings before timing. Stop if a filter matches no cases.

```bash
"$guard" --timeout 200 --cooldown 3 -- vk-evolve bench --no-download --gpu 0 --llama-bench "$STOCK/llama-bench" --compare "$PATCHED/llama-bench" --model "$MODEL" --reps 3 --delay 1 --json
"$guard" --timeout 200 --cooldown 3 -- vk-evolve bench --no-download --gpu 0 --llama-bench "$PATCHED/llama-bench" --compare "$STOCK/llama-bench" --model "$MODEL" --reps 3 --delay 1 --json
```

The other ports used these checks with `OLMOE_MODEL` pointing to `olmoe-1b-7b-0125-instruct-q4_k_m.gguf`.

```bash
check_case "$TG" MUL_MAT 'type_a=(q4_K|q5_K),type_b=f32,m=1023,n=1,k=4096,bs=\[1,1\]'
smoke_model "$TG" "$MODEL"
check_case "$MOE" MUL_MAT_ID 'type_a=q4_K,type_b=f32,n_mats=16,n_used=8,b=0,m=1536,n=48,k=512,m_v=0,ids_offset=0,skip=0'
smoke_model "$MOE" "$OLMOE_MODEL"
check_case "$BF" MUL_MAT 'type_a=bf16,type_b=f32,m=100,n=(9|16),k=96,bs=\[1,1\]'
smoke_model "$BF" "$MODEL"
```
