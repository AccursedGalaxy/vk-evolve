#![cfg(unix)]

use std::fs;
use std::process::Command;

#[test]
fn failed_harness_cannot_supply_a_winning_time() {
    let root = std::env::temp_dir().join(format!("vk-sweep-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let script = root.join("eval.sh");
    let run = |subcommand, json, extra: &[&str]| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_vk-evolve"));
        cmd.arg(subcommand).arg("--harness").arg(&root);
        if subcommand == "sweep" {
            cmd.args(["--cooldown", "0"]);
        }
        if json {
            cmd.arg("--json");
        }
        cmd.args(extra).output().unwrap()
    };
    let pass = "echo 'status=PASS validation=on verified=1 val_errors=0 non_finite=0 max_abs_err=0 rmse=0 median_us=2 min_us=1 max_us=3 tflops=1'";
    let untimed = pass.replace(
        "median_us=2 min_us=1 max_us=3 tflops=1",
        "median_us=0 min_us=0 max_us=0 tflops=0 iters=0",
    );
    let verify_only = &["--", "--iters", "0"];
    for json in [false, true] {
        fs::write(&script, &untimed).unwrap();
        let out = run("eval", json, verify_only);
        assert!(out.status.success());
        if json {
            let result: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(result["verification_only"], true);
            assert_eq!(result["passed"], true);
        } else {
            let text = String::from_utf8(out.stdout).unwrap();
            assert!(text.contains("verification only") && !text.contains("median="));
        }
        assert!(!run("sweep", json, &[]).status.success());
        assert!(!run("eval", json, &[]).status.success());
        for invalid in [
            untimed.replace("iters=0", "iters=1"),
            untimed.replace("iters=0", ""),
            untimed.replace("verified=1", "verified=0"),
            untimed.replace("val_errors=0", "val_errors=1"),
        ] {
            fs::write(&script, invalid).unwrap();
            assert!(!run("eval", json, verify_only).status.success());
        }
        fs::write(&script, format!("{pass}\nexit 1")).unwrap();
        assert!(!run("eval", json, &[]).status.success());
        assert!(!run("sweep", json, &[]).status.success());
        fs::write(&script, pass.replace("verified=1", "")).unwrap();
        assert!(!run("sweep", json, &[]).status.success());
        fs::write(&script, pass).unwrap();
        assert!(run("sweep", json, &[]).status.success());
        assert!(!run("eval", json, verify_only).status.success());
    }
    fs::remove_dir_all(root).unwrap();
}
