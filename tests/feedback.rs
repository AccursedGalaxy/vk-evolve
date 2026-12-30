use serde_json::{Value, json};
use std::fs;
use std::process::Command;

fn row(pp: bool, avg: f64, sd: f64) -> Value {
    json!({
        "build_commit": "efa8709", "build_number": 13132, "backends": "Vulkan",
        "gpu_info": "RX 9070", "cpu_info": "Ryzen", "model_filename": "/private/model.gguf",
        "model_type": "qwen2 3B Q4_K - Medium", "model_size": 2098976768u64,
        "model_n_params": 3397103616u64, "n_batch": 2048, "n_ubatch": 512,
        "type_k": "f16", "type_v": "f16", "flash_attn": 1,
        "n_prompt": if pp {512} else {0}, "n_gen": if pp {0} else {128}, "n_depth": 4096,
        "avg_ts": avg, "stddev_ts": sd, "samples_ts": [avg - sd, avg, avg + sd]
    })
}

#[test]
fn offline_patch_evidence() {
    let dir = std::env::temp_dir().join(format!("vk-feedback-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let write = |name: &str, rows: Vec<Value>| {
        fs::write(dir.join(name), serde_json::to_vec(&rows).unwrap()).unwrap();
    };
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_vk-evolve"))
            .current_dir(&dir)
            .args(args)
            .output()
            .unwrap()
    };
    // RX 9070 pp512@d4096 means and spreads, with synthetic samples.
    write("a", vec![row(true, 5297.37, 117.65), row(false, 180., 0.1)]);
    write("b", vec![row(true, 5596.08, 269.04), row(false, 179., 0.1)]);
    let ab = run(&["compare", "a", "b"]);
    assert!(ab.status.success());
    let text = String::from_utf8(ab.stdout).unwrap();
    assert!(text.contains("+5.64% | - | overlapping spread"));
    assert!(text.contains("repeat in reverse"));
    assert!(!text.contains("/private/"));
    write("b2", vec![row(false, 183., 0.1), row(true, 5600., 10.)]);
    write("a2", vec![row(false, 181., 0.1), row(true, 5300., 10.)]);
    let compare = || run(&["compare", "a", "b", "--reverse", "b2", "a2", "--json"]);
    let result = compare();
    assert!(result.status.success());
    let pairs: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert!(!pairs.to_string().contains("/private/"));
    let rows = &pairs["rows"];
    assert_eq!(rows[0]["assessment"], "overlapping spread");
    assert_eq!(rows[1]["assessment"], "direction changed");
    assert_eq!(rows[1]["patched_first"]["test"], "tg128@d4096");
    assert_eq!(rows[1]["patched_first"]["baseline_avg_ts"], 181.);
    assert_eq!(rows[1]["patched_first"]["candidate_avg_ts"], 183.);

    write("a", vec![row(true, 5000., 10.), row(false, 190., 0.1)]);
    write("b2", vec![row(true, 5400., 10.), row(false, 178., 0.1)]);
    let pairs: Value = serde_json::from_slice(&compare().stdout).unwrap();
    assert_eq!(pairs["rows"][0]["assessment"], "faster in both");
    assert_eq!(pairs["rows"][1]["assessment"], "slower in both");
    for (key, value) in [
        ("build_commit", json!("abcdef0")),
        ("gpu_info", json!("Other GPU")),
        ("flash_attn", json!(0)),
        ("n_depth", json!(0)),
        ("model_size", json!(1)),
        ("stddev_ts", json!(0)),
        ("samples_ts", json!([1., 2., 3.])),
    ] {
        let mut rows = vec![row(true, 5300., 10.), row(false, 181., 0.1)];
        for r in &mut rows {
            r[key] = value.clone();
        }
        write("a2", rows);
        assert!(!compare().status.success(), "{key}");
    }
    assert!(!run(&["compare", "a", "a"]).status.success());

    let log = "Vulkan Timings:\nADD: 1 x 100 us = 100 us\nTotal time: 100 us.\n".repeat(3)
        + "Vulkan Timings:\nMUL_MAT_VEC q4_K m=11008 n=1 k=2048: 72 x 38 us = 2736 us\nTotal time: 2736 us.\n";
    fs::write(dir.join("perf.log"), log).unwrap();
    let profile = run(&[
        "profile",
        "--log",
        "perf.log",
        "--skip-blocks",
        "3",
        "--json",
    ]);
    let parsed: Value = serde_json::from_slice(&profile.stdout).unwrap();
    assert_eq!(parsed["blocks"], 1);
    assert_eq!(parsed["by_signature"][0]["dispatches"], 72);
    assert_eq!(parsed["by_signature"][0]["share_pct"], 100.);
    assert!(
        !run(&["profile", "--log", "perf.log", "--skip-blocks", "4"])
            .status
            .success()
    );
    fs::remove_dir_all(dir).unwrap();
}
