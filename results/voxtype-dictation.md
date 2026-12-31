# Voxtype dictation on the RX 6800 XT

The local build with the [VoxASR patch](../patches/voxtype/voxasr.patch)
used 189 MiB less peak resident VRAM than packaged Voxtype 1.4.4. Median
transcription time was 240 ms lower in each group. The builds used
different compiler settings, so this comparison cannot tell us how much
of either difference came from the patch alone.

All 11 recordings produced the same text with both builds, including case
and punctuation. The recordings have no human-corrected reference.

## Same audio, full context

One paired run per clip, alternating order within each group. The saved
recordings ranged from 10.62 to 55.36 seconds. The 22.5-second split follows
Voxtype's short-context cutoff. Both builds used full context in both groups.

| Clip group | Count | Packaged median | Patched local median | Packaged peak | Patched local peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Up to 22.5 s | 6 | 565 ms | 325 ms | 1,905 MiB | 1,716 MiB |
| Over 22.5 s | 5 | 960 ms | 720 ms | 1,909 MiB | 1,720 MiB |

These are CLI transcription times. Median model load took 400–410 ms
across the four groups. The daemon starts loading when recording begins.
Shorter recordings can still leave part of the load on the critical path.
The benchmark samples resident VRAM every 20 ms and can miss brief peaks.
An earlier comparison stopped for live dictation. The table uses the
subsequent complete run.

## Public replay checks

The final replay command ran ten pairs with Vulkan validation enabled.
Both processes loaded the layer in every pair. All transcripts matched
exactly and the runner found no validation errors.

| Clip | Language | Pairs | Packaged median | Patched local median |
| --- | --- | ---: | ---: | ---: |
| JFK prefix, 0.85 s | Auto | 1 | 510 ms | 270 ms |
| JFK, 11 s | Auto | 3 | 550 ms | 310 ms |
| JFK, 11 s | English | 3 | 310 ms | 310 ms |
| [VoxASR sample](https://github.com/peteonrails/voxasr/blob/864c51056c03ad28695259b7184db9fbbe981da9/bench/long35.wav), 36.43 s | Auto | 3 | 3,310 ms | 2,840 ms |

Fixed English skips language detection and showed no timing difference
at the CLI's precision. The long clip crosses the first 30 s window.
These validation runs use different audio and settings from the saved
recordings above. The long clip peaked at 2,013 MiB packaged and
1,824 MiB locally.

## Stop to last character, including recognition and typing

An isolated Sway session used software rendering and a virtual ALSA input
that played each sample at 16 kHz. A raw-mode reader in Foot timed
the last byte from the stop signal and compared the received text with the
daemon transcript. Each cell gives two runs in order. The second run
repeated the test after the fixture gained startup diagnostics.

| Input | Packaged + system wtype | Patched local + modified wtype + 15 ms delay | Delivered text |
| --- | ---: | ---: | --- |
| 0.85 s prefix | 509 / 516 ms | 267 / 270 ms | All exact |
| 11 s sample | 979 / 986 ms | 341 / 314 ms | All exact |
| 27.76 s saved clip | 2,384 / 2,399 ms | 407 / 433 ms | All exact |

The 82–83% reduction on the saved clip is the combined effect of switching
builds, removing two 2 ms sleeps per key in wtype and adding 15 ms before
typing. These runs cannot separate the savings from each change.
An earlier packaged run delivered different bytes from its own transcript.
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
  The baseline was the packaged Vulkan binary. The patched local release
  build disabled link-time optimization and used 16 codegen units. Both
  used Whisper Large V3 Turbo F16 and on-demand loading. The timing tables
  above use automatic language detection.
- The public CLI comparisons verified that the validation layer loaded
  and found no validation errors. The 11 saved pairs ran without it.
  Only this GPU and model were measured. A second AMD GPU and typing in
  a different application under GNOME or KDE remain untested.

Set `long` to the linked VoxASR WAV before running the public checks.

```sh
lab=build/voxtype-lab
candidate="$lab/voxtype/target/release/voxtype"
ffmpeg -loglevel error -i build/whisper.cpp/samples/jfk.wav -t 0.85 -c:a pcm_s16le "$lab/tiny.wav"
cargo build --locked
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation target/debug/vk-evolve voxtype --candidate "$candidate" --pairs 3 build/whisper.cpp/samples/jfk.wav
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation target/debug/vk-evolve voxtype --candidate "$candidate" --pairs 3 --language en build/whisper.cpp/samples/jfk.wav
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation target/debug/vk-evolve voxtype --candidate "$candidate" --pairs 3 "$long"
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
