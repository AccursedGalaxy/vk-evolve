"""Compare local Voxtype dictation settings without changing the daemon or saving text."""

import argparse
import contextlib
import fcntl
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "benchmarks/safe_gpu_run.sh"
SAMPLE = ROOT / "build/whisper.cpp/samples/jfk.wav"
LOCK = ROOT / "runs/qwen4-lab/gpu.lock"


@contextlib.contextmanager
def gpu_lock():
    """Share the lab lock when present and serialize replays within the user session."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime:
        raise SystemExit("Voxtype needs an active desktop session")
    with contextlib.ExitStack() as stack:
        locks = [
            stack.enter_context((Path(runtime) / "vk-evolve-voxtype.lock").open("a"))
        ]
        if LOCK.exists():
            locks.append(stack.enter_context(LOCK.open()))
        for lock in locks:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("GPU benchmark already running") from None
        yield


class Run(NamedTuple):
    ms: int
    peak: float
    text: str
    load_ms: int


def vram_mib(pid):
    """Sample AMD resident VRAM once per DRM client."""
    clients = {}
    for fd in Path(f"/proc/{pid}/fdinfo").glob("*"):
        try:
            data = fd.read_text()
        except FileNotFoundError:
            continue
        client = re.search(r"drm-client-id:\s+(\d+)", data)
        used = re.search(r"drm-resident-vram:\s+(\d+) KiB", data)
        if client and used:
            clients[client[1]] = int(used[1])
    return sum(clients.values()) / 1024


def sensors():
    junction = next(
        Path("/sys/class/drm").glob("card*/device/hwmon/*/temp2_input"), None
    )
    if not junction:
        raise SystemExit("Missing GPU junction sensor")
    cpu = next(
        (
            p.with_name(p.name.replace("label", "input"))
            for p in Path("/sys/class/hwmon").glob("hwmon*/temp*_label")
            if p.read_text().strip() == "Tctl"
        ),
        None,
    )
    return junction, cpu


def check_host(junction, cpu):
    if (LOCK.parent / "vulkan-opt/STOP").exists():
        raise SystemExit("GPU stop requested")
    if not 0 < int(junction.read_text()) < 95000 or (
        cpu and not 0 < int(cpu.read_text()) < 90000
    ):
        raise SystemExit("Thermal stop")
    state = Path(os.environ["XDG_RUNTIME_DIR"]) / "voxtype/state"
    if state.exists() and state.read_text().strip() in {"recording", "transcribing"}:
        raise SystemExit("Stopping replay for live dictation")


def transcribe(config, audio, binary="voxtype"):
    status = subprocess.check_output(["voxtype", "status"], text=True).strip()
    if status != "idle":
        raise SystemExit("Voxtype must be idle before replay")
    thermal = sensors()
    check_host(*thermal)
    executable = shutil.which(binary)
    if not executable:
        raise SystemExit("Voxtype binary missing or not executable")
    target = Path(executable).resolve()
    command = [
        GUARD,
        "--timeout",
        "20",
        "--",
        executable,
        "-c",
        config,
        "--source",
        "local",
        "--engine",
        "whisper",
        "--whisper-mode",
        "local",
        "transcribe",
        audio,
    ]
    peak = 0
    verify_layer = "VK_LAYER_KHRONOS_validation" in os.environ.get(
        "VK_INSTANCE_LAYERS", ""
    )
    layer_seen = False
    with (
        os.fdopen(os.memfd_create("replay"), "w+b") as output,
        subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT) as proc,
    ):
        children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children")
        try:
            while proc.poll() is None:
                check_host(*thermal)
                try:
                    for pid in children.read_text().split():
                        if Path(f"/proc/{pid}/exe").resolve() == target:
                            peak = max(peak, vram_mib(pid))
                            if verify_layer and peak and not layer_seen:
                                layer_seen = (
                                    "libVkLayer_khronos_validation.so"
                                    in Path(f"/proc/{pid}/maps").read_text()
                                )
                except (FileNotFoundError, ProcessLookupError):
                    pass
                time.sleep(0.02)
        finally:
            if proc.poll() is None:
                proc.terminate()
        output.seek(0)
        log = output.read().decode()
    return parse_run(log, proc.returncode, peak, verify_layer, layer_seen)


def parse_run(log, returncode, peak, verify_layer, layer_seen):
    timing = re.search(r"Transcription completed in ([0-9.]+)s .*?\n", log)
    if returncode or not timing or "Using the native engine for Whisper" not in log:
        raise SystemExit(f"Guard or native transcription failed (exit {returncode})")
    load = re.search(r"model loaded on vulkan:.*? in ([0-9.]+)s", log)
    if not peak or not load:
        raise SystemExit("Could not verify Vulkan and sample GPU memory")
    if verify_layer and not layer_seen:
        raise SystemExit("Could not verify the Vulkan validation layer")
    if re.search(r"Validation Error|VUID-|SYNC-HAZARD", log):
        raise SystemExit("Vulkan validation failed")
    transcript, marker, _ = log[timing.end() :].rpartition("\n[safe_gpu_run] rc=0 ")
    if not marker or not transcript.startswith("\n"):
        raise SystemExit("Unexpected transcript format")
    transcript = transcript[1:]
    if not transcript.strip():
        raise SystemExit("Missing transcript")
    return Run(
        round(float(timing[1]) * 1000), peak, transcript, round(float(load[1]) * 1000)
    )


def duration_s(audio):
    with wave.open(str(audio), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            16000,
            1,
            2,
        ):
            raise SystemExit("Use a mono 16 kHz PCM16 WAV")
        return duration


def compare(clips, pairs, candidate, language="auto"):
    binaries = {"stock": "voxtype"}
    if candidate:
        binaries["candidate"] = candidate.resolve()
    else:
        binaries["short"] = "voxtype"
    results = {name: [] for name in binaries}
    exact = words = 0
    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / "config.toml"
        for index, audio in enumerate(clips):
            runs = []
            for i in range(pairs):
                for name in binaries if (index + i) % 2 == 0 else reversed(binaries):
                    config.write_text(
                        f'[whisper]\nmodel = "large-v3-turbo"\nlanguage = "{language}"\n'
                        "on_demand_loading = true\ncontext_window_optimization = "
                        + ("true" if name == "short" else "false")
                        + "\n"
                    )
                    row = transcribe(config, audio.resolve(), binaries[name])
                    runs.append(row.text)
                    results[name].append((row.ms, row.load_ms, row.peak))
            exact += len(set(runs)) == 1
            words += len({tuple(re.findall(r"\w+", s.casefold())) for s in runs}) == 1
            print(f"Checked {index + 1}/{len(clips)} clips", flush=True)
    for name, rows in results.items():
        times, loads, peaks = zip(*rows)
        ms = statistics.median(times)
        load = statistics.median(loads)
        print(
            f"{name}: {ms:g} ms transcription, {load:g} ms model load (medians), "
            f"{max(peaks):.0f} MiB sampled peak"
        )
    print(
        f"Exact matches {exact}/{len(clips)}, normalized word matches {words}/{len(clips)}"
    )
    if exact != len(clips):
        raise SystemExit("Transcript changed. Check accuracy before rollout.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("audio", nargs="?", type=Path)
    source.add_argument("--saved", type=Path, help="directory of local recording pairs")
    parser.add_argument(
        "--candidate", type=Path, help="compare two binaries at full context"
    )
    parser.add_argument("--pairs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--language", choices=("auto", "en"), default="auto")
    args = parser.parse_args()
    if args.saved:
        clips = sorted(
            p
            for p in args.saved.glob("*/audio.wav")
            if p.parent.name.isdigit()
            and (p.parent / "baseline.txt").is_file()
            and (p.parent / "meta.json").is_file()
        )
    else:
        clips = [args.audio or SAMPLE]
    if not clips:
        parser.error("No complete recording pairs found")
    try:
        durations = [duration_s(p) for p in clips]
    except (OSError, EOFError, wave.Error):
        parser.error("Cannot read input as a WAV file")
    if min(durations) <= 0 or max(durations) > 60.6:
        parser.error("Use nonempty clips within the 60 second recording limit")
    if not args.candidate and max(durations) > 22.5:
        parser.error(
            "Short context only applies up to 22.5 seconds. Use --candidate for longer clips."
        )
    if args.candidate and not shutil.which(args.candidate.resolve()):
        parser.error("Candidate missing or not executable")
    if not shutil.which("voxtype"):
        parser.error("Install Voxtype and start its daemon before replay")
    print(
        f"Clips {len(clips)}, {min(durations):.2f}–{max(durations):.2f} s, large-v3-turbo, language {args.language}",
        flush=True,
    )

    with gpu_lock():
        if args.saved and min(durations) <= 22.5 < max(durations):
            for short in (True, False):
                group = [p for p, d in zip(clips, durations) if (d <= 22.5) == short]
                print("Up to 22.5 s" if short else "Over 22.5 s", flush=True)
                compare(group, args.pairs, args.candidate, args.language)
        else:
            compare(clips, args.pairs, args.candidate, args.language)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.SubprocessError, ValueError):
        raise SystemExit(
            "Replay failed. Check Voxtype, GPU sensors and file access."
        ) from None
