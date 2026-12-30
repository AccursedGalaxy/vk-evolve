"""Exercise the CLI against the pinned upstream tree without a Vulkan driver."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PIN = "2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5"
GPU = dict(
    index=0,
    name="RX 6800 XT",
    vendor="AMD",
    vendor_id=0x1002,
    device_id=0x73BF,
    device_type="Discrete GPU",
    api_version="1.3",
    driver_name="radv",
    driver_info="Mesa",
    vram_mib=16384,
    host_visible_vram_mib=16384,
    uma=False,
    rebar=True,
    bar1_trap=False,
    subgroup_size=64,
    min_subgroup_size=32,
    max_subgroup_size=64,
    shared_memory_bytes=65536,
    fp16=True,
    int_dot=True,
    coopmat=False,
    bf16=False,
    architecture="AMD_RDNA2",
    warnings=[],
    tips=[],
)


def check(binary, source, tmp, bundle):
    def git(*args):
        return subprocess.check_output(["git", "-C", source, *args], text=True).strip()

    manifest_path = bundle / "patches/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert git("rev-parse", "HEAD") == PIN
    before = git("status", "--porcelain")
    for entry in manifest["patches"]:
        if entry["repo"] != "llama.cpp" or entry["status"] == "merged_upstream":
            continue
        variants = [entry, *entry.get("ports", [])]
        (port,) = [v for v in variants if PIN.startswith(v["base_commit"])]
        git("apply", "--check", bundle / port["patch_path"])

    doctor = tmp / "doctor.json"
    doctor.write_text(
        json.dumps(dict(os="linux", arch="x86_64", vulkan=dict(available=True, devices=[GPU])))
    )
    cmd = [binary, "recommend", "--repo", "llama.cpp", "--doctor-json", doctor, "--json"]
    unchecked = json.loads(subprocess.check_output(cmd, cwd=tmp))
    assert unchecked["checkout_commit"] is None
    assert all(p["compatibility"] == "unchecked" for p in unchecked["applicable_patches"])
    assert all("apply " not in c and " checkout " not in c for c in unchecked["next_commands"])

    saved = tmp / "user's devices.json"
    saved.write_text(json.dumps(dict(os="linux", arch="x86_64", vulkan=dict(
        available=True, devices=[GPU, dict(GPU, index=1)]
    ))))
    replay = json.loads(subprocess.check_output(
        [binary, "recommend", "--repo", "llama.cpp", "--doctor-json", saved, "--gpu", "1", "--json"],
        cwd=tmp,
    ))
    follow = next(c for c in replay["next_commands"] if c.startswith("vk-evolve recommend "))
    if sys.platform == "win32":
        # Translate the PowerShell escape for an apostrophe to POSIX for shlex.
        follow = follow.replace("''", r"'\''")
    args = shlex.split(follow)
    args[0] = binary
    args[args.index("<source-root>")] = source
    assert "--doctor-json" in args and "--gpu" in args
    checked = json.loads(subprocess.check_output([*args, "--json"], cwd=tmp))
    assert checked["saved_doctor"] and checked["gpu"]["index"] == 1
    assert checked["checkout_commit"] == PIN

    report = json.loads(subprocess.check_output([*cmd, "--checkout", source], cwd=tmp))
    external = subprocess.check_output(
        [*cmd, "--checkout", source, "--manifest", manifest_path], cwd=tmp
    )
    assert json.loads(external) == report
    assert report["saved_doctor"] and report["checkout_commit"] == PIN
    patches = report["applicable_patches"]
    assert {p["id"] for p in patches} == {
        "llama-prefill-rdna2",
        "llama-moe-rdna2",
        "llama-tg128-rdna2",
        "llama-bf16-scalar",
    }
    for p in patches:
        assert p["compatibility"] == "applies" and PIN.startswith(p["base_commit"])
        assert p["status"] == "experimental"
        assert p["report_path"] == "results/llama-2a9fb59-ports.md"
        if p["id"] == "llama-prefill-rdna2":
            assert p["verified_on"] and p["verification"] == "hardware_verified"
            assert "+14.4%" not in p["expected_gain"]
        else:
            assert p["verification"] == "correctness_only" and "%" not in p["expected_gain"]
        git("apply", "--check", bundle / p["patch_path"])
    assert all(" checkout " not in c and "efa8709" not in c for c in report["next_commands"])

    arc = dict(
        GPU, name="Arc A770", vendor="Intel", vendor_id=0x8086, device_id=0x56A0,
        driver_name="Intel", driver_info="", architecture="INTEL_ARC_ALCHEMIST",
    )
    windows = tmp / "windows.json"
    windows.write_text(
        json.dumps(dict(os="windows", arch="x86_64", vulkan=dict(available=True, devices=[arc])))
    )
    intel = json.loads(subprocess.check_output(
        [binary, "recommend", "--repo", "llama.cpp", "--doctor-json", windows,
         "--checkout", source, "--json"], cwd=tmp,
    ))
    a770 = next(p for p in intel["applicable_patches"] if p["id"] == "llama-flash-attn-a770")
    assert a770["compatibility"] == "applies" and a770["verification"] == "static_only"

    radeon = json.loads((ROOT / "results/leaderboard/amd-rx-9070-radv-llama.json").read_text())
    gpu = dict(radeon["gpu"], architecture="AMD_RDNA4")
    rx_doctor = tmp / "rx9070.json"
    rx_doctor.write_text(json.dumps(dict(os="linux", arch="x86_64", vulkan=dict(
        available=True, devices=[gpu]
    ))))
    log = tmp / "profile.log"
    log.write_text("Vulkan Timings:\nMUL_MAT q6_K m=2048 n=512 k=11008: 1 x 5 us = 5 us\n"
                   "MUL_MAT_VEC q6_K m=151936 n=1 k=2048: 1 x 15 us = 15 us\nTotal time: 20 us.\n")
    replay_cmd = [*cmd, "--checkout", source, "--profile-log", log]
    replay_cmd[replay_cmd.index(doctor)] = rx_doctor
    replay = json.loads(subprocess.check_output(replay_cmd, cwd=tmp))
    q6 = replay["applicable_patches"][0]
    assert q6["id"] == "llama-q6k-scale-prefetch" and q6["verification"] == "static_only"
    assert q6["matched_profile_share_pct"] == 25.0 and q6["compatibility"] == "applies"
    log.write_text(log.read_text().replace("MUL_MAT q6_K", "MUL_MAT q3_K"))
    assert not json.loads(subprocess.check_output(replay_cmd, cwd=tmp))["next_commands"]

    # A missing local asset and a conflicting historical diff must both fail closed.
    entry = next(p for p in manifest["patches"] if p["id"] == "llama-prefill-rdna2")
    entry.pop("ports")
    manifest["patches"] = [entry]
    custom = tmp / "manifest.json"
    custom.write_text(json.dumps(manifest))
    local = tmp / entry["patch_path"]
    local.parent.mkdir()
    for expected in ["unavailable", "incompatible"]:
        if expected == "incompatible":
            local.write_bytes((bundle / entry["patch_path"]).read_bytes())
        blocked = json.loads(
            subprocess.check_output([*cmd, "--checkout", source, "--manifest", custom], cwd=tmp)
        )
        assert not blocked["applicable_patches"]
        assert blocked["skipped_patches"][0]["compatibility"] == expected
        assert all("apply " not in c and "--compare" not in c for c in blocked["next_commands"])
    nested = subprocess.run([*cmd, "--checkout", source / "ggml"], cwd=tmp, capture_output=True)
    assert nested.returncode != 0 and not nested.stdout
    assert git("rev-parse", "HEAD") == PIN and git("status", "--porcelain") == before
    print("Pinned patches apply. Offline checks passed for RX 6800 XT, RX 9070 and Windows A770.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else ROOT
        check(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(tmp), bundle)
