"""Time a single Voxtype build from the stop signal to the last byte in Foot."""

import argparse
import contextlib
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tty
import wave

import voxtype

LAB = voxtype.ROOT / "build/voxtype-lab"


def receive(root):
    tty.setraw(0)
    (root / "ready").touch()
    data = bytearray()
    while select.select([0], [], [], 0.4 if data else 72)[0]:
        chunk = os.read(0, 16384)
        if not chunk:
            break
        end = time.monotonic_ns()
        data.extend(chunk)
    if data:
        (root / "received").write_bytes(data)
        (root / "end").write_text(str(end))


@contextlib.contextmanager
def child(command, env):
    with subprocess.Popen(
        command,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as proc:
        try:
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()


def wait_for(predicate, thermal, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        voxtype.check_host(*thermal)
        if predicate():
            return
        time.sleep(0.015)
    raise SystemExit("Isolated desktop timed out")


def measure(root, guard, binary, seconds, thermal):
    runtime = root / "voxtype"

    def idle():
        state = runtime / "state"
        return state.exists() and state.read_text().strip() == "idle"

    wait_for(idle, thermal)
    pid = int((runtime / "pid").read_text())
    proc = Path(f"/proc/{pid}")
    children = Path(f"/proc/{guard.pid}/task/{guard.pid}/children")
    if (
        str(pid) not in children.read_text().split()
        or (proc / "exe").resolve() != binary.resolve()
    ):
        raise SystemExit("Cannot verify isolated daemon")
    with contextlib.ExitStack() as stack:
        handle = os.pidfd_open(pid)
        stack.callback(os.close, handle)
        time.sleep(0.3)
        voxtype.check_host(*thermal)
        before = voxtype.vram_mib(pid)
        signal.pidfd_send_signal(handle, signal.SIGUSR1)
        wait_for(
            lambda: (runtime / "state").read_text().strip() == "recording", thermal
        )
        deadline = time.monotonic() + seconds + 0.15
        peak = 0

        def sample():
            nonlocal peak
            peak = max(peak, voxtype.vram_mib(pid))

        def recorded():
            sample()
            return time.monotonic() >= deadline

        def delivered():
            sample()
            return (root / "end").exists() and idle()

        wait_for(recorded, thermal, seconds + 2)
        stop = time.monotonic_ns()
        signal.pidfd_send_signal(handle, signal.SIGUSR2)
        wait_for(delivered, thermal, 8)
        elapsed = (int((root / "end").read_text()) - stop) / 1e6
        exact = (runtime / "last-transcript").read_bytes() == (
            root / "received"
        ).read_bytes()
        time.sleep(0.3)
        after = voxtype.vram_mib(pid)
        signal.pidfd_send_signal(handle, signal.SIGTERM)
        if guard.wait(timeout=7) or not peak or elapsed <= 0:
            raise SystemExit("Invalid desktop measurement")
        print(f"Stop to last byte {elapsed:.1f} ms, exact delivery {exact}")
        print(
            f"Resident VRAM (MiB) before {before:g}, peak {peak:.1f}, after {after:g}"
        )
        if before or after or not exact:
            raise SystemExit("Idle VRAM or delivery check failed")


def trial(root, args, duration):
    model = "ggml-large-v3-turbo.bin"
    models = root / "data/voxtype/models"
    models.mkdir(parents=True)
    (models / model).symlink_to(Path.home() / ".local/share/voxtype/models" / model)
    with wave.open(str(args.audio), "rb") as wav:
        (root / "audio.raw").write_bytes(wav.readframes(wav.getnframes()))
    (root / "alsa.conf").write_text("pcm.!default { type sample }\n")
    (root / "sway.conf").write_text("xwayland disable\noutput * mode 1024x768\n")
    config = root / "config.toml"
    config.write_text("""state_file = "auto"
[hotkey]
enabled = false
[audio]
device = "default"
sample_rate = 16000
max_duration_secs = 60
pause_media = false
[whisper]
on_demand_loading = true
model = "large-v3-turbo"
language = "auto"
context_window_optimization = false
[output]
mode = "type"
type_delay_ms = 0
fallback_to_clipboard = false
""")
    # Keep the real display, microphone and session bus out of the test.
    env = dict(
        PATH="/usr/bin",
        LANG="C.UTF-8",
        HOME=str(root),
        XDG_RUNTIME_DIR=str(root),
        XDG_DATA_HOME=str(root / "data"),
        XDG_CONFIG_HOME=str(root),
        XDG_STATE_HOME=str(root / "state"),
        XDG_SESSION_TYPE="wayland",
        WLR_BACKENDS="headless",
        WLR_RENDERER="pixman",
        WLR_LIBINPUT_NO_DEVICES="1",
        ALSA_CONFIG_PATH=str(root / "alsa.conf"),
        ALSA_PLUGIN_DIR=str(LAB),
        SAMPLE_PCM=str(root / "audio.raw"),
    )
    thermal = voxtype.sensors()
    with contextlib.ExitStack() as stack:
        stack.enter_context(child(["sway", "-c", root / "sway.conf"], env))
        wait_for(lambda: any(p.is_socket() for p in root.glob("wayland-*")), thermal)
        env["WAYLAND_DISPLAY"] = str(
            next(p for p in root.glob("wayland-*") if p.is_socket())
        )
        stack.enter_context(
            child(
                [
                    "foot",
                    "-c",
                    "/dev/null",
                    sys.executable,
                    Path(__file__).resolve(),
                    "--receive",
                    root,
                ],
                env,
            )
        )
        wait_for(lambda: (root / "ready").exists(), thermal)
        if args.wtype:
            (root / "bin").mkdir()
            (root / "bin/wtype").symlink_to(args.wtype.resolve())
            env.update(PATH=f"{root}/bin:/usr/bin", VOXTYPE_PRE_TYPE_DELAY="15")
        cmd = [
            voxtype.GUARD,
            "--timeout",
            str(int(duration) + 16),
            "--",
            args.binary,
            "-c",
            config,
            "--source",
            "local",
            "--engine",
            "whisper",
            "--whisper-mode",
            "local",
            "daemon",
        ]
        guard = stack.enter_context(child(cmd, env))
        measure(root, guard, args.binary, duration, thermal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("/usr/bin/voxtype"))
    parser.add_argument(
        "--wtype", type=Path, help="private wtype with a 15 ms startup delay"
    )
    args = parser.parse_args()
    duration = voxtype.duration_s(args.audio)
    if not 0 < duration < 59.8:
        parser.error("Use a clip shorter than 59.8 s to allow for trailing silence")
    if not (LAB / "libasound_module_pcm_sample.so").is_file():
        parser.error("Build the sample ALSA plugin first")
    for path in [args.binary, args.wtype]:
        if path and not shutil.which(path.resolve()):
            parser.error("Missing executable")
    with voxtype.gpu_lock(), tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        if subprocess.check_output(["voxtype", "status"], text=True).strip() != "idle":
            raise SystemExit("Live Voxtype must be idle")
        trial(Path(folder), args, duration)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--receive"]:
        receive(Path(sys.argv[2]))
    else:
        main()
