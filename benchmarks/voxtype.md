# Voxtype dictation

The goal is to get text into the focused app quickly and leave GPU memory
free for a local language model between recordings. Track stop-to-text time
separately from transcription time. A fast decoder can still feel slow if
the app types one character at a time.

Voxtype 1.4.4 runs Whisper Large V3 Turbo F16 through
[VoxASR](https://github.com/peteonrails/voxasr/tree/02fea00392590b616b1f5c12133272d2165de70f).
The native Vulkan path bypasses the project's ggml patches.

## Replay a recording

Run from the root of a source checkout or unpacked release with Python 3.10+
and an idle Voxtype 1.4.4 daemon. Use Linux with AMD GPU memory counters,
a junction sensor, and a local Large V3 Turbo F16 model. Keep other GPU
workloads idle. Use a trusted candidate and a mono 16 kHz PCM16 WAV.

```sh
candidate=build/voxtype-lab/voxtype/target/release/voxtype
vk-evolve voxtype --candidate "$candidate" --pairs 3 recording.wav
```

Both processes run through `benchmarks/safe_gpu_run.sh`. They use the
local Whisper engine and full context. Language detection defaults to
`auto`. Add `--language en` on an English recording to skip detection
and test the path that always encodes the first window. Use a recording
longer than 30 seconds with `auto` to exercise later windows.
The benchmark checks for native Vulkan execution, samples process VRAM
every 20 ms, and fails if text differs. It never prints transcripts.
Use `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` for correctness runs.
The script checks that the layer loaded and rejects validation errors.

The CLI uses `benchmarks/voxtype.py` and the guard in the current directory.
For a source build, use `cargo run --locked -- voxtype` in place of
`vk-evolve voxtype`. The [build instructions](#build-the-local-candidate)
cover the two independent patches.

## Check short context separately

Without `--candidate`, the Python entry point compares full and short
context on the installed binary. The default sample comes from a
whisper.cpp checkout under `build/`.

```sh
python3 benchmarks/voxtype.py
ffmpeg -loglevel error -i build/whisper.cpp/samples/jfk.wav -t 5.2 -c:a pcm_s16le /tmp/voxtype-prefix.wav
python3 benchmarks/voxtype.py /tmp/voxtype-prefix.wav
```

RX 6800 XT, RADV 26.3.1, default power profile, memory clock observed at
1000 MHz. One pair per clip with Voxtype 1.4.4 and VoxASR `02fea00`.
These are CLI transcription times. They exclude loading the model and
typing the result. VRAM samples every 50 ms can miss brief peaks.

| Clip | Full context | Short context | Sampled peak in both | Output |
| --- | ---: | ---: | ---: | --- |
| JFK, 11 s | 530 ms | 390 ms | 1905 MiB | Exact match |
| First 5.2 s | 500 ms | 600 ms | 1905 MiB | Punctuation changed |

Keep full context for now. Short context only applies through 22.5 seconds
and slowed the shorter clip on repeat. Agreement with the baseline alone
cannot establish accuracy. Use corrected references for future speech tests.

## Compare saved recordings

Keep private recordings and metadata outside Git. Pass a directory with
numbered subdirectories, each containing `audio.wav`, `baseline.txt` and
`meta.json`. The benchmark reads only the WAV and uses the other files
as markers for complete pairs.

```sh
vk-evolve voxtype --candidate "$candidate" --saved /path/to/recordings
```

The script groups saved clips at 22.5 seconds and reports median model load,
median transcription time and peak resident VRAM. It samples the process
every 20 ms. The two builds must produce identical text on every replay.
The normalized comparison ignores punctuation and case to help explain a
mismatch. The collector's original transcript comes from a different audio
stream, so it doesn't count toward this check.

## Measure desktop delivery

Use the [desktop fixture](voxtype_desktop.py) on Linux with Sway, Foot,
ALSA development headers, a C compiler and the model in
`~/.local/share/voxtype/models/`. It creates a private headless Wayland
session and a [virtual microphone](voxtype/sample.c) in place of the
desktop input. Start with a public clip. The fixture writes temporary
audio and text under `/dev/shm` and removes them on normal exit.

```sh
lab=build/voxtype-lab
mkdir -p "$lab"
cc -shared -fPIC -DPIC -Wall -Werror benchmarks/voxtype/sample.c -lasound -o "$lab/libasound_module_pcm_sample.so"
python3 benchmarks/voxtype_desktop.py recording.wav
python3 benchmarks/voxtype_desktop.py recording.wav --binary "$candidate" --wtype "$lab/wtype/wtype"
```

Each run compares the terminal bytes against that daemon's transcript.
The timer includes recognition and typing. Passing both `--binary` and
`--wtype` changes the recognizer, typing helper and pre-typing delay
together. To hold the helper and delay constant, pass only `--binary`.
Use the CLI replay on the same WAV to compare recognition across builds.
The fixture fails if delivery differs or the daemon retains VRAM.
It sets `whisper.on_demand_loading = true` to load during recording and
release the model afterward. Check subsecond commands separately.

The extra typing delay in wtype 0.4 comes from two fixed 2 ms sleeps per key.
The [local patch](../patches/voxtype/wtype.patch) keeps both Wayland
round trips. Use a private copy for Voxtype and set
`VOXTYPE_PRE_TYPE_DELAY=15` in its service. That gives the app time to load
the new keymap before the first character. Test in the target application
before relying on this setting. Keep the system wtype unchanged.

## Build the local candidate

The [VoxASR patch](../patches/voxtype/voxasr.patch) reuses the first
encoder pass from language detection when the offset is zero and the
context matches. Each later window still runs the encoder. Whisper's
convolutions, attention and feed-forward layers share temporary buffers
when their lifetimes don't overlap. Both changes apply to CPU and Vulkan
Whisper sessions. Only the F16 Vulkan model with 1280 audio features and
four decoder layers gets the more compact weight allocations.

Start with sibling checkouts of [Voxtype](https://github.com/peteonrails/voxtype),
[VoxASR](https://github.com/peteonrails/voxasr) and [wtype](https://github.com/atx/wtype)
in `build/voxtype-lab`. Use Voxtype
`daff7e54d18e419ccf80ad98413ae8afd8bf943c`, VoxASR
`02fea00392590b616b1f5c12133272d2165de70f` and wtype
`d71be3a7b3f93b534a2823fd68cabd7ac2a02359`. The commands below assume
clean, disposable checkouts. The Vulkan build skips the optional OpenVINO
Git override to avoid fetching its submodules.
The patches target separate upstream trees and stay outside the embedded
ggml-vulkan registry. See the [VoxASR license](https://github.com/peteonrails/voxasr/blob/02fea00392590b616b1f5c12133272d2165de70f/LICENSE)
and [wtype license](https://github.com/atx/wtype/blob/d71be3a7b3f93b534a2823fd68cabd7ac2a02359/LICENSE).

```sh
patches="$PWD/patches/voxtype"
cd build/voxtype-lab
git -C voxasr apply --check "$patches/voxasr.patch"
git -C voxasr apply "$patches/voxasr.patch"
git -C wtype apply --check "$patches/wtype.patch"
git -C wtype apply "$patches/wtype.patch"
(cd voxasr && cargo test -p voxasr-core --lib)
sed -i '/^voxasr = { git/c\voxasr = { path = "../voxasr/crates/voxasr", optional = true }' voxtype/Cargo.toml
sed -i '/^openvino-genai = { git/d' voxtype/Cargo.toml
(cd voxtype && CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  CMAKE_BUILD_PARALLEL_LEVEL=2 cargo build --release --bin voxtype --features gpu-vulkan -j 3)
cd wtype
wayland-scanner private-code protocol/virtual-keyboard-unstable-v1.xml virtual-keyboard-unstable-v1-protocol.c
wayland-scanner client-header protocol/virtual-keyboard-unstable-v1.xml virtual-keyboard-unstable-v1-client-protocol.h
cc -O2 -Wall -DVERSION='"0.4-local"' main.c virtual-keyboard-unstable-v1-protocol.c -lwayland-client -lxkbcommon -o wtype
```
