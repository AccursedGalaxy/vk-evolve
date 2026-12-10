# `llama.cpp` RDNA 2 generation (`tg128`) stock baseline profile

## Environment

- Date: 2026-12-09
- GPU: AMD Radeon RX 6800 XT (RADV NAVI21 / `gfx1030`, 16 GB VRAM, 512 GB/s GDDR6 theoretical bandwidth, 128 MB Infinity Cache, Wave32/64, 64 KB LDS, no `VK_KHR_cooperative_matrix`)
- GPU power / clocks: `power_dpm_force_performance_level=manual`, `pp_power_profile_mode=COMPUTE`, 1000 MHz VRAM clock (`pp_dpm_mclk` state 3)
- CPU: AMD Ryzen 7 5800X (8c/16t)
- Driver / Vulkan: Mesa 26.2.5-arch1.1, Vulkan API 1.4.354
- `llama.cpp` commit: `756aea708a097e27c1aa437c4f1a2059c592ab8a` (stock, unpatched)
- Model: `qwen2.5-3b-instruct-q4_k_m.gguf` (1.95 GiB, 3.40 B params, 36 layers, GQA 16Q/2KV, `hsk=hsv=128`, `Q4_K` + `Q6_K` weights, 1.923 GB of matrix weights read per token)

## Clean `llama-bench` baseline (`-fa 1 -p 0 -n 128 -r 3 --delay 1`)

Measured without `GGML_VK_PERF_LOGGER=1` via `./benchmarks/safe_gpu_run.sh`.

| KV cache | Context depth | Throughput (t/s) | Wall-clock (us/tok) | Effective model BW (GB/s) | % of 512 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `f16` / `f16` | `d=0` | `173.87 ± 0.16` | 5,751.4 | 334.3 | 65.3% |
| `f16` / `f16` | `d=4096` | `159.27 ± 4.76` | 6,278.6 | 306.3 | 59.8% |
| `q8_0` / `q8_0` | `d=0` | `164.82 ± 0.03` | 6,067.2 | 317.0 | 61.9% |
| `q8_0` / `q8_0` | `d=4096` | `152.69 ± 5.31` | 6,549.2 | 293.6 | 57.3% |

## Per-token GPU profile (`GGML_VK_PERF_LOGGER=1`, steady-state median of tokens 16 to 128)

### `f16` KV cache (`d=0`: 5,747.1 us/tok, 509 dispatches/tok; `d=4096`: 6,118.4 us/tok, 509 dispatches/tok)

| Op | Dispatches | `d=0` (us) | `d=0` Share | `d=4096` (us) | `d=4096` Share | Avg (us/call, `d=0`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `MUL_MAT_VEC q4_K m=11008 k=2048` (`gate`/`up`) | 72 | 2,202.1 | 38.3% | 2,202.4 | 36.0% | 30.58 |
| `MUL_MAT_ADD q6_K m=2048 k=11008` (`down`) | 18 | 819.8 | 14.3% | 820.9 | 13.4% | 45.55 |
| `MUL_MAT_ADD q4_K m=2048 k=11008` (`down`) | 18 | 611.1 | 10.6% | 610.1 | 10.0% | 33.95 |
| `MUL_MAT_ADD q4_K m=2048 k=2048` (`Q`/`O`) | 71 | 577.8 | 10.1% | 579.1 | 9.5% | 8.14 |
| `MUL_MAT_VEC q6_K m=151936 k=2048` (`lm_head`) | 1 | 515.9 | 9.0% | 517.5 | 8.5% | 515.92 |
| `RMS_NORM_MUL` (`2048`) | 73 | 254.8 | 4.4% | 256.5 | 4.2% | 3.49 |
| `FLASH_ATTN_EXT` (`hsk=128, 16Q/2KV`) | 36 | 225.4 | 3.9% | 594.9 | 9.7% | 6.26 (`16.52` at `d=4096`) |
| `MUL_MAT_ADD q4_K m=256 k=2048` (`K`/`V`) | 54 | 116.0 | 2.0% | 116.1 | 1.9% | 2.15 |
| `GLU` | 36 | 103.1 | 1.8% | 102.8 | 1.7% | 2.86 |
| `ROPE` | 36 | 88.7 | 1.5% | 88.6 | 1.4% | 2.46 |
| `ROPE_VIEW_SET_ROWS` | 36 | 83.2 | 1.4% | 83.2 | 1.4% | 2.31 |
| `SET_ROWS` | 36 | 83.0 | 1.4% | 83.0 | 1.4% | 2.31 |
| `MUL_MAT_ADD q6_K m=256 k=2048` (`K`/`V`) | 18 | 48.5 | 0.8% | 48.9 | 0.8% | 2.69 |
| `MUL_MAT_VEC q4_K m=2048 k=2048` (layer 0 `Q`) | 1 | 8.2 | 0.1% | 8.2 | 0.1% | 8.24 |
| `GET_ROWS` + `ADD` | 3 | 6.9 | 0.1% | 6.9 | 0.1% | 2.32 |
| Total GPU kernel sum | 509 | 5,747.1 | 100% | 6,118.4 | 100% | - |

### `MUL_MAT_VEC` bandwidth breakdown (`f16` KV `d=0`)

| Shape | Weight MB/call | Time (us/call) | Achieved BW (GB/s) | % of 512 GB/s | WG mode |
| --- | ---: | ---: | ---: | ---: | --- |
| `q6_K m=151936 k=2048` (`lm_head`) | 255.25 | 515.92 | 494.8 | 96.6% | `SUBGROUP` (32, `rm=2`) |
| `q4_K m=11008 k=2048` (`gate`/`up`) | 12.68 | 30.58 | 414.7 | 81.0% | `SUBGROUP` (32, `rm=1`) |
| `q6_K m=2048 k=11008` (`down`) | 18.49 | 45.55 | 406.0 | 79.3% | `SUBGROUP` (32, `rm=2`) |
| `q4_K m=2048 k=11008` (`down`) | 12.68 | 33.95 | 373.5 | 73.0% | `SUBGROUP` (32, `rm=1`) |
| `q4_K m=2048 k=2048` (`Q`/`O`) | 2.36 | 8.14 | 289.8 | 56.6% | `SUBGROUP` (32, `rm=1`) |
| `q4_K`/`q6_K m=256 k=2048` (`K`/`V`) | 0.29-0.43 | 2.15-2.69 | 137-160 | 27-31% | `SUBGROUP` (32, `rm=1/2`) |

Aggregate across all `MUL_MAT_VEC` and `MUL_MAT_ADD` ops is 4,899.4 us/tok (85.2% of GPU time) at 392.5 GB/s (76.7% of 512 GB/s).

### `q8_0` KV cache (`d=0`: 6,160.8 us/tok, 689 dispatches/tok; `d=4096`: 6,464.9 us/tok, 689 dispatches/tok)

Compared to `f16` KV at `d=0`, `q8_0` KV adds 180 dispatches/token (+413.7 us GPU kernel time):
- 144 small `f32` matmuls for KV rotation: `MUL_MAT f32 m=64 n=32 k=64` (82.7 us), `MUL_MAT_VEC f32 m=64 n=4 k=64` (82.2 us), `MUL_MAT f32 m=128 n=16 k=128` (72.3 us), `MUL_MAT_VEC f32 m=128 n=2 k=128` (69.7 us), totaling 306.9 us/tok.
- `ROPE_VIEW_SET_ROWS` does not fuse under `q8_0` KV, splitting into 72 `ROPE` (165.4 us) + 72 `SET_ROWS` (162.4 us), adding 72.9 us/tok over `f16` KV.
- At `d=4096`, `FLASH_ATTN_EXT` itself is faster on `q8_0` (548.6 us vs 594.9 us), but the +380 us of per-token KV rotation and unfused RoPE/copy overhead leaves `q8_0` KV slower overall (`152.69` vs `159.27 t/s`).

## Findings

1. `FLASH_ATTN_EXT` is only 3.9% of decode time at `d=0` (and 9.7% at `d=4096`), and PR #34153 only changes the `n_rows >= 64` prefill path, so Flash Attention changes barely move `tg128`.
2. Clean wall-clock at `d=0` (`5,751.4 us/tok`) matches the GPU kernel timestamp sum (`5,747.1 us/tok`) within 4 us/tok. Host submission overhead is negligible; kernels and intra-command-buffer barriers saturate the GPU.
3. `MUL_MAT_VEC` accounts for 85.2% of `f16` decode time (`4,899 us/tok`), with an uneven bandwidth profile across shapes. `lm_head` (`q6_K`) reaches 494.8 GB/s (96.6% of peak), setting the hardware ceiling. `gate`/`up` (`q4_K`, 38.3% of total time) runs at 414.7 GB/s, `down` (`q4_K`, 10.6%) drops to 373.5 GB/s (3.4 us slower than `gate`/`up` for the same 12.68 MB weight matrix), and `Q`/`O` (`q4_K`, 10.1% in `MUL_MAT_ADD`, 10.2% including layer 0 `Q`) runs at 289.8 GB/s.
4. Small ops sit near a ~2.2 us dispatch and barrier floor (up to 3.49 us for `RMS_NORM_MUL`). 292 of 509 dispatches per token (`RMS_NORM_MUL`, `GLU`, `ROPE`, `ROPE_VIEW_SET_ROWS`, `SET_ROWS`, `K`/`V` MMV, `GET_ROWS` + `ADD`) each take 2.15-3.49 us, totaling 784.2 us/tok (13.6%).
5. Setting `GGML_VK_DISABLE_MMVQ=1` (float dequant instead of `q8_1` MMVQ) on `f16` KV (`-p 0 -n 128 -d 0,4096 -r 3 --delay 1`) gives `173.75 ± 0.31 t/s` (`d=0`) and `161.64 ± 1.33 t/s` (`d=4096`), which is neutral against stock (`173.87` and `159.27 t/s`). Decode is bound by memory bandwidth and occupancy.

## Reproduction commands

```bash
# Clean wall-clock baseline (f16 KV and q8_0 KV, d=0 and d=4096)
./benchmarks/safe_gpu_run.sh --timeout 90 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -ctk f16 -ctv f16 -p 0 -n 128 -d 0,4096 -r 3 --delay 1
./benchmarks/safe_gpu_run.sh --timeout 90 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -ctk q8_0 -ctv q8_0 -p 0 -n 128 -d 0,4096 -r 3 --delay 1

# Per-op GPU timing profile (example: f16 KV d=0)
GGML_VK_PERF_LOGGER=1 ./benchmarks/safe_gpu_run.sh --timeout 60 --cooldown 3 -- \
  ./build/llama.cpp/build/bin/llama-bench -m build/models/qwen2.5-3b-instruct-q4_k_m.gguf \
  -fa 1 -ctk f16 -ctv f16 -p 0 -n 128 -r 1
```
