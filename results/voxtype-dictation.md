# Voxtype dictation on the RX 6800 XT

The build with the [VoxASR patch](../patches/voxtype/voxasr.patch) cut median
transcription time by 240 ms in each group. Peak resident VRAM fell by
189 MiB. All 11 recordings produced the same text with both
builds, including case and punctuation. This checks for changes relative
to stock. The recordings have no human-corrected reference.

## Same audio, full context

One paired run per clip, alternating order within each group. The saved
recordings ranged from 10.62 to 55.36 seconds. The 22.5-second split follows
Voxtype's short-context cutoff. Both builds used full context in both groups.

| Clip group | Count | Stock median | Patched median | Stock peak | Patched peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Up to 22.5 s | 6 | 565 ms | 325 ms | 1,905 MiB | 1,716 MiB |
| Over 22.5 s | 5 | 960 ms | 720 ms | 1,909 MiB | 1,720 MiB |

These are CLI transcription times. Median model load took 400–410 ms
across the four groups. The daemon starts loading when recording begins.
Shorter recordings can still leave part of the load on the critical path.
The benchmark samples resident VRAM every 20 ms and can miss brief peaks.
An earlier comparison stopped for live dictation. The table uses the
subsequent complete run.

## Stop to last character

An isolated Sway session used software rendering and a virtual ALSA input
that played each sample at 16 kHz. A raw-mode reader in Foot timed
the last byte from the stop signal and compared the received text with the
daemon transcript. Each cell gives two runs in order. The second run
repeated the test after the fixture gained startup diagnostics.

| Input | Stock | Patched | Delivered text |
| --- | ---: | ---: | --- |
| 0.85 s prefix | 509 / 516 ms | 267 / 270 ms | All exact |
| 11 s sample | 979 / 986 ms | 341 / 314 ms | All exact |
| 27.76 s saved clip | 2,384 / 2,399 ms | 407 / 433 ms | All exact |

The 82–83% reduction on the saved clip includes recognition and delivery.
An earlier stock trial delivered different bytes from its own transcript.
The table uses fresh runs of both builds with the published fixture.

The daemon held zero resident VRAM before recording and after delivery.
The patched run includes the [wtype change](../patches/voxtype/wtype.patch)
and a 15 ms delay before each typing invocation. Without that delay, either
helper could lose the first character in Foot. With it, all 24 synthetic
typing trials passed, including mixed Unicode text and 1,000 ASCII
characters. Other apps and compositors may handle the keymap differently.
The isolated desktop lacked the system tray and notifications. Only the
packaged binary had its on-screen indicator installed next to it.

## Environment

- RX 6800 XT, Mesa RADV 26.3.1, Vulkan validation layers 1.4.363.1.
  Power profile `auto` (`BOOTUP_DEFAULT`). Observed `pp_dpm_mclk` readings
  included 673 and 1000 MHz during the comparisons. Clocks were unlocked.
- Repository base `e834b3e83910`, Voxtype 1.4.4 (`daff7e54`), VoxASR
  `02fea003`, wtype 0.4 (`d71be3a7`). See the [build commands](../benchmarks/voxtype.md#build-the-local-candidate).
  Stock was the packaged Vulkan binary. The local release build disabled
  link-time optimization. Both used Whisper Large V3 Turbo F16, automatic
  language detection and on-demand loading.
- The public CLI comparisons verified that the validation layer loaded
  and found no validation errors. The 11 saved pairs ran without it.
  Only this GPU and model were measured.

```sh
lab=build/voxtype-lab
candidate="$lab/voxtype/target/release/voxtype"
ffmpeg -loglevel error -i build/whisper.cpp/samples/jfk.wav -t 0.85 -c:a pcm_s16le "$lab/tiny.wav"
cargo build --locked
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation target/debug/vk-evolve voxtype --candidate "$candidate" build/whisper.cpp/samples/jfk.wav
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation target/debug/vk-evolve voxtype --candidate "$candidate" "$lab/tiny.wav"
target/debug/vk-evolve voxtype --candidate "$candidate" --saved "$HOME/.local/state/vk-evolve/voice"
```

The [desktop fixture](../benchmarks/voxtype_desktop.py) starts each daemon
through `benchmarks/safe_gpu_run.sh`. Set `clip` to a local WAV. The 11 s
run used the candidate first. The other two used stock first.

```sh
cc -shared -fPIC -DPIC -Wall -Werror benchmarks/voxtype/sample.c -lasound -o "$lab/libasound_module_pcm_sample.so"
python3 -B benchmarks/voxtype_desktop.py "$clip"
python3 -B benchmarks/voxtype_desktop.py "$clip" --binary "$candidate" --wtype "$lab/wtype/wtype"
```
