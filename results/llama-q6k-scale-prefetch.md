# Does reading Q6_K scales earlier help prompt processing?

**Hardware tests needed on RX 7900 XTX and RX 9070.** The [earlier RX 9070 test](llama-rdna4-ab.md) combined two changes. On a 14B Q6_K model, the four prompt results ranged from −0.45% to −0.22%. That leaves the effect of each change unknown.

The [isolated patch](../patches/llama.cpp/2a9fb59/llama-q6k-scale-prefetch.patch) loads the scales and multiplier with the quantized weights. It leaves the inner loop and tile sizes alone. Earlier loads may hide memory latency, but keeping values live longer may increase register pressure. No speedup has been measured.

The shader change reaches dense and expert Q6_K integer cooperative matrix operations on **any vendor** using this path, including AMD, Intel and NVIDIA. The registry targets discrete RDNA 3 and 4 for the first tests. Q3_K, NVFP4, scalar matmul and token generation use unchanged code. Start from stock each time. Both [older candidates](llama-rdna3-q6k-ab-kit.md) already include this change.

## Environment and static checks

Linux x86-64, [llama.cpp `2a9fb59`](https://github.com/ggml-org/llama.cpp/commit/2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5), glslc 2026.4 and SPIRV-Tools 2026.4, Vulkan 1.2 target. No GPU or driver ran these checks. Mesa, power profile and `pp_dpm_mclk` do not apply. Patch SHA-256 is `f5a200c0147a321eb2d9213b12ba8589b46464adf86f4fdd111c2627e0995499`.

From the vk-evolve source tree, run `python3 tests/check_q6k.py /path/to/clean/llama.cpp` at the pinned revision. The check applies the patch in a temporary directory, syntax-checks the test cases and compares the generated `mul_mmq_cm1.comp` recipes. All 52 stock and 52 patched modules passed `spirv-val`. Only the four Q6_K disassemblies changed (dense and expert, each with F32 or BF16 output). The patch also passed `git apply --check` at [`4697453`](https://github.com/ggml-org/llama.cpp/commit/46974534e211561782ef15fe145db495d09871de).

## Test on Linux with stock llama.cpp tools

Run from the vk-evolve directory with Bash. Set `LLAMA` to an existing llama.cpp clone and `MODEL` to the absolute path of a dense Q6_K GGUF that fits in VRAM. Use the same model for all runs. The commands assume the target GPU is Vulkan0. Check the device before proceeding.

```bash
set -euo pipefail
pin=2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5
patch="$PWD/patches/llama.cpp/2a9fb59/llama-q6k-scale-prefetch.patch"
work=$(mktemp -d)
for side in stock patched; do
    git -C "$LLAMA" worktree add --detach "$work/$side" "$pin"
done
git -C "$work/patched" apply --check "$patch"
git -C "$work/patched" apply "$patch"
for side in stock patched; do
    cmake -S "$work/$side" -B "$work/$side/build" -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build "$work/$side/build" --target test-backend-ops llama-bench -j 4
done
guard=(./benchmarks/safe_gpu_run.sh --timeout 200 --cooldown 3 --)
check="$work/patched/build/bin/test-backend-ops"
export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
"${guard[@]}" "$check" test -b Vulkan0 -o MUL_MAT -p 'type_a=q6_K,type_b=f32,m=2048,n=512,k=11008,bs=\[1,1\]'
"${guard[@]}" "$check" test -b Vulkan0 -o MUL_MAT_ID -p 'type_a=q6_K,type_b=f32,n_mats=4,n_used=4,b=0,m=512,n=129,k=2048,'
```

The patch adds both cases. The dense dimensions come from the [RX 9070 profile](https://github.com/AccursedGalaxy/vk-evolve/blob/main/results/leaderboard/amd-rx-9070-radv-llama.json). The expert case sends 129 tokens to each expert to exercise a partial tile. Require a CPU-reference pass for each case, the validation layer loaded, zero validation errors and finite outputs. Stop on any failure, skipped case or empty filter.

```bash
run_bench() {
    local bin="$work/$1/build/bin"
    shift
    LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "${guard[@]}" \
        "$bin/llama-bench" -dev Vulkan0 -ngl 99 -m "$MODEL" -fa 1 --delay 1 -o json "$@"
}
for side in stock patched; do
    GGML_VK_PERF_LOGGER=1 run_bench "$side" -p 512 -n 0 -r 1 \
        > "$work/$side-smoke.json" 2> "$work/$side.log"
done
echo "$work"
```

Inspect both logs for validation errors and `MUL_MAT q6_K` prompt rows. An operation name alone cannot identify a shader. Confirm the dispatched Q6_K shader uses cooperative matrix instructions in a GPU capture if possible. Otherwise mark dispatch as inferred. On RADV, check register use and spills in a separate run with `RADV_DEBUG=shaderstats`.

```bash
unset VK_INSTANCE_LAYERS GGML_VK_PERF_LOGGER RADV_DEBUG
for label in stock-1 patched-1 patched-2 stock-2; do
    run_bench "${label%-*}" -p 512,2048 -n 128 -d 0,4096 -r 3 > "$work/$label.json"
done
```

Keep the four files separate. [Share the results on #15](https://github.com/AccursedGalaxy/vk-evolve/issues/15) even if they are flat or slower. Include the model digest, driver, Vulkan version, power profile and memory clock under load. Redact private paths consistently. A dense model provides no expert throughput evidence.

Compare each workload and depth separately, using stock as the denominator in both orders. If the prompt gain survives both orders and exceeds run-to-run variation, check another affected GPU and inspect regressions before proposing it upstream. If both boards stay flat, retire this candidate and test the loop change separately.
