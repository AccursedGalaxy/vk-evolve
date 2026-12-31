import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from benchmarks import voxtype, voxtype_desktop


class ReplayTest(unittest.TestCase):
    def test_desktop_startup_reports_exit_without_child_output(self):
        command = [
            sys.executable,
            "-c",
            "import sys; print('private'); sys.exit('ALSA lib private')",
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            voxtype_desktop.child(command, {"XDG_RUNTIME_DIR": tmp}) as worker,
            patch.object(voxtype, "check_host"),
            self.assertRaises(SystemExit) as result,
        ):
            voxtype_desktop.wait_for(lambda: False, (), worker, "Voxtype startup")
        self.assertEqual(
            str(result.exception),
            "Voxtype startup exited with status 1. Check the sample ALSA plugin and device",
        )
        self.assertTrue(worker[1].closed)

    def test_require_complete_native_output_and_requested_validation(self):
        log = (
            "Whisper model loaded on vulkan:0 in 0.41s\n"
            "Using the native engine for Whisper\n"
            "Transcription completed in 0.29s (7 chars)\n\n"
            "private\n[safe_gpu_run] rc=0 elapsed=1s\n"
        )
        self.assertEqual(
            voxtype.parse_run(log, 0, 1700, True, True),
            voxtype.Run(290, 1700, "private", 410),
        )
        for data, code, peak, seen in (
            (log, 0, 1700, False),
            (log, 124, 1700, True),
            (log, 0, 0, True),
            (log.replace("vulkan", "cpu"), 0, 1700, True),
            (log.replace("private", ""), 0, 1700, True),
            (log.split("[safe_gpu_run]")[0], 0, 1700, True),
            ("Validation Error\n" + log, 0, 1700, True),
        ):
            with self.assertRaises(SystemExit) as result:
                voxtype.parse_run(data, code, peak, True, seen)
            self.assertNotIn("private", str(result.exception))

    def test_cli_rejects_invalid_input_before_running_voxtype(self):
        binary = voxtype.ROOT / "target/debug/vk-evolve"
        if not binary.is_file():
            self.skipTest("Build the debug CLI to exercise argument forwarding")
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "private.wav"
            with wave.open(str(audio), "wb") as file:
                file.setparams((2, 2, 16000, 0, "NONE", ""))
                file.writeframes(b"\0" * 64)
            cmd = [binary, "voxtype", "--candidate", "unused"]
            for args, message in (
                ([audio], "mono 16 kHz PCM16"),
                (["--saved", tmp], "No complete recording pairs"),
                ([audio, "--saved", tmp], "cannot be used with"),
                ([audio, "--pairs", "4"], "invalid value"),
                ([audio, "--language", "bad"], "invalid value"),
            ):
                result = subprocess.run(
                    [*cmd, *args], cwd=voxtype.ROOT, capture_output=True, text=True
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertNotIn("private", result.stderr + result.stdout)

    def test_compare_each_clip_and_alternate_order(self):
        order = []

        def replay(config, audio, binary):
            self.assertIn("context_window_optimization = false", config.read_text())
            self.assertIn('language = "auto"', config.read_text())
            order.append(Path(binary).name)
            return voxtype.Run(500, 1800, audio.stem, 400)

        output = io.StringIO()
        with (
            patch.object(voxtype, "transcribe", replay),
            contextlib.redirect_stdout(output),
        ):
            voxtype.compare(
                [Path("private1.wav"), Path("private2.wav")], 2, Path("new")
            )
        self.assertEqual(
            order,
            ["voxtype", "new", "new", "voxtype", "new", "voxtype", "voxtype", "new"],
        )
        self.assertIn("Exact matches 2/2", output.getvalue())
        self.assertNotIn("private", output.getvalue())

    def test_fixed_english_applies_to_both_builds(self):
        configs = []

        def replay(config, audio, binary):
            configs.append(config.read_text())
            return voxtype.Run(500, 1800, "private", 400)

        with (
            patch.object(voxtype, "transcribe", replay),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            voxtype.compare([Path("clip.wav")], 1, Path("new"), "en")
        self.assertEqual(len(configs), 2)
        self.assertEqual(configs[0], configs[1])
        self.assertIn('language = "en"', configs[0])

    def test_fail_on_punctuation_and_word_changes_without_printing_text(self):
        for candidate, words in [("Private.", 1), ("Private private", 0)]:
            with self.subTest(words=words):
                output = io.StringIO()
                runs = [voxtype.Run(500, 1800, s, 400) for s in ("Private", candidate)]
                with (
                    patch.object(voxtype, "transcribe", side_effect=runs),
                    contextlib.redirect_stdout(output),
                ):
                    with self.assertRaisesRegex(SystemExit, "Transcript changed"):
                        voxtype.compare([Path("test.wav")], 1, Path("new"))
                self.assertIn(f"normalized word matches {words}/1", output.getvalue())
                self.assertNotIn("Private", output.getvalue())
