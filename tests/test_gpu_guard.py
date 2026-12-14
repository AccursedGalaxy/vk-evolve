import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest


class GuardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        script = Path("benchmarks/safe_gpu_run.sh").read_text()
        self.guard = self.root / "guard.sh"
        script = script.replace("/sys/class/drm/card*/device/hwmon/hwmon*", "sensor")
        self.assertNotIn("/sys/", script)
        self.guard.write_text(script)
        (self.root / "sensor").mkdir()
        self.temp = self.root / "sensor/temp2_input"
        self.temp.write_text("40000")

    def run_guard(self, timeout, command):
        return subprocess.Popen(
            ["bash", self.guard, "--cooldown", "0", "--timeout", str(timeout),
             "--", "bash", "-c", command], cwd=self.root, start_new_session=True,
        )

    def test_exit_code(self):
        with self.run_guard(5, 'test "$SAFE_GPU_RUN_ACTIVE" = 1 && exit 7') as guard:
            self.assertEqual(guard.wait(timeout=6), 7)

    def test_stops_workers(self):
        for case in ("timeout", "thermal", "interrupt", "terminate", "leader_exit"):
            with self.subTest(case=case):
                pidfile = self.root / case
                command = f"""(trap '' TERM; echo $BASHPID > {case}; exec sleep 15) &
                    {"sleep 0.3" if case == "leader_exit" else "wait"}"""
                with self.run_guard(1 if case == "timeout" else 8, command) as guard:
                    for _ in range(100):
                        if pidfile.exists() and pidfile.stat().st_size:
                            break
                        time.sleep(0.02)
                    worker = int(pidfile.read_text())
                    self.assertNotEqual(os.getpgid(worker), guard.pid)
                    if case == "thermal":
                        self.temp.write_text("96000")
                    elif case == "interrupt":
                        guard.send_signal(signal.SIGINT)
                    elif case == "terminate":
                        guard.terminate()
                    expected = {"interrupt": 130, "terminate": 143, "leader_exit": 0}
                    self.assertEqual(guard.wait(timeout=7), expected.get(case, 124))
                    self.temp.write_text("40000")
                    stat = Path(f"/proc/{worker}/stat")
                    try:
                        self.assertEqual(stat.read_text().split()[2], "Z")
                    except FileNotFoundError:
                        pass


if __name__ == "__main__":
    unittest.main()
