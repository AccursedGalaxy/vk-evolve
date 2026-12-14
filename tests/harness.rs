#![cfg(unix)]

use std::fs;
use std::process::Command;

#[test]
fn failed_harness_cannot_supply_a_winning_time() {
    let root = std::env::temp_dir().join(format!("vk-sweep-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let script = root.join("eval.sh");
    let run = |subcommand, json| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_vk-evolve"));
        cmd.arg(subcommand).arg("--harness").arg(&root);
        if subcommand == "sweep" {
            cmd.args(["--cooldown", "0"]);
        }
        if json {
            cmd.arg("--json");
        }
        cmd.output().unwrap()
    };
    let pass = "echo 'status=PASS validation=on verified=1 val_errors=0 non_finite=0 max_abs_err=0 rmse=0 median_us=2 min_us=1 max_us=3 tflops=1'";
    for json in [false, true] {
        fs::write(&script, format!("{pass}\nexit 1")).unwrap();
        assert!(!run("eval", json).status.success());
        assert!(!run("sweep", json).status.success());
        fs::write(&script, pass.replace("verified=1", "")).unwrap();
        assert!(!run("sweep", json).status.success());
        fs::write(&script, pass).unwrap();
        assert!(run("sweep", json).status.success());
    }
    fs::remove_dir_all(root).unwrap();
}
