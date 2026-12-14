use serde::Serialize;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Serialize)]
pub struct EvalMetrics {
    pub status: String,
    pub gpu: String,
    pub shape: String,
    pub validation: String,
    pub verified: bool,
    pub verification_only: bool,
    pub val_errors: u32,
    pub non_finite: u32,
    pub max_abs_err: f64,
    pub rmse: f64,
    pub median_us: f64,
    pub min_us: f64,
    pub max_us: f64,
    pub tflops: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SweepCandidate {
    pub label: String,
    pub args: Vec<String>,
    pub metrics: Option<EvalMetrics>,
    pub error: Option<String>,
}

/// Parse the single-line summary emitted by `harnesses/flash_attn/fa_bench.cpp`.
pub fn parse_fa_bench_output(output: &str) -> Option<EvalMetrics> {
    let line = output
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with("status="))?;

    let status = extract_token(line, "status=")?;
    let gpu = extract_quoted(line, "gpu=").unwrap_or_default();
    let shape = extract_token(line, "shape=").unwrap_or_default();
    let validation = extract_token(line, "validation=").unwrap_or_default();
    let val_errors: u32 = extract_token(line, "val_errors=")?.parse().ok()?;
    let non_finite: u32 = extract_token(line, "non_finite=")?.parse().ok()?;
    let max_abs_err: f64 = extract_token(line, "max_abs_err=")?.parse().ok()?;
    let rmse: f64 = extract_token(line, "rmse=")?.parse().ok()?;
    let median_us: f64 = extract_token(line, "median_us=")?.parse().ok()?;
    let min_us: f64 = extract_token(line, "min_us=")?.parse().ok()?;
    let max_us: f64 = extract_token(line, "max_us=")?.parse().ok()?;
    let tflops: f64 = extract_token(line, "tflops=")?.parse().ok()?;

    let verified = extract_token(line, "verified=").as_deref() == Some("1");
    let verification_only = extract_token(line, "iters=").as_deref() == Some("0");
    let timings = [min_us, median_us, max_us, tflops];
    let timing_ok = if verification_only {
        timings == [0.0; 4]
    } else {
        timings.iter().all(|v| v.is_finite() && *v > 0.0)
            && min_us <= median_us
            && median_us <= max_us
    };
    let passed = status == "PASS"
        && verified
        && validation == "on"
        && val_errors == 0
        && non_finite == 0
        && [max_abs_err, rmse]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
        && timing_ok;

    Some(EvalMetrics {
        status: if passed { "PASS" } else { "FAIL" }.into(),
        gpu,
        shape,
        validation,
        verified,
        verification_only,
        val_errors,
        non_finite,
        max_abs_err,
        rmse,
        median_us,
        min_us,
        max_us,
        tflops,
        passed,
    })
}

fn extract_token(line: &str, key: &str) -> Option<String> {
    line.split_whitespace()
        .find_map(|s| s.strip_prefix(key))
        .map(str::to_owned)
}

fn extract_quoted(line: &str, key: &str) -> Option<String> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    let after_open = rest.strip_prefix('"')?;
    let end = after_open.find('"')?;
    Some(after_open[..end].to_string())
}

pub fn run_eval(
    eval_script: &Path,
    shader: Option<&Path>,
    extra_args: &[String],
) -> Result<(EvalMetrics, String), String> {
    if !eval_script.exists() {
        return Err(format!(
            "Harness script not found: {}",
            eval_script.display()
        ));
    }

    let mut cmd = Command::new("bash");
    cmd.arg(eval_script);
    if let Some(sh) = shader {
        cmd.arg(sh);
    } else if !extra_args.is_empty() {
        // eval.sh treats $1 as the shader path (defaulting when empty).
        cmd.arg("");
    }
    cmd.args(extra_args);

    let out = cmd
        .output()
        .map_err(|e| format!("Failed to execute {}: {e}", eval_script.display()))?;

    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let metrics =
        parse_fa_bench_output(&String::from_utf8_lossy(&out.stdout)).ok_or_else(|| {
            format!(
                "Harness exited with {} without a parseable status line:\n{}",
                out.status,
                combined.trim()
            )
        })?;

    let verification_only = extra_args
        .windows(2)
        .rfind(|pair| pair[0] == "--iters")
        .is_some_and(|pair| pair[1].parse::<u32>() == Ok(0));
    if metrics.verification_only != verification_only {
        return Err("Harness timing mode disagrees with the requested iteration count.".into());
    }
    if !out.status.success() && metrics.passed {
        return Err(format!(
            "Harness reported PASS but exited with {}",
            out.status
        ));
    }
    Ok((metrics, combined))
}

pub fn default_fa_sweep_grid(shape_preset: &str) -> Vec<(String, Vec<String>)> {
    let (shape_args, d_split) = match shape_preset {
        "llama128" => (
            vec![
                "--hsk", "128", "--hsv", "128", "--nh", "16", "--n", "1024", "--kv", "1024",
            ],
            "8",
        ),
        _ => (
            // Default: Whisper large-v3-turbo encoder shape
            vec![
                "--hsk", "64", "--hsv", "64", "--nh", "20", "--n", "1500", "--kv", "1500",
            ],
            "4",
        ),
    };

    let configs: Vec<(&str, &[&str])> = vec![
        (
            "stock-wave64 (sg64/wg256/rs1/br8/bc32/lim1920)",
            &[
                "--sg", "64", "--wg", "256", "--row-split", "1", "--br", "8", "--bc", "32",
                "--limit-shmem", "1920",
            ],
        ),
        (
            "wave32-br8-bc32 (sg32/wg64/rs2)",
            &[
                "--sg", "32", "--wg", "64", "--row-split", "2", "--br", "8", "--bc", "32",
                "--limit-shmem", "0",
            ],
        ),
        (
            "wave32-br16-bc32 (sg32/wg64/rs2)",
            &[
                "--sg", "32", "--wg", "64", "--row-split", "2", "--br", "16", "--bc", "32",
                "--limit-shmem", "0",
            ],
        ),
        (
            "wave32-br16-bc64 (sg32/wg128/rs4)",
            &[
                "--sg", "32", "--wg", "128", "--row-split", "4", "--br", "16", "--bc", "64",
                "--limit-shmem", "0",
            ],
        ),
    ];

    configs
        .into_iter()
        .map(|(label, cfg_args)| {
            let mut full: Vec<String> = shape_args.iter().map(|s| s.to_string()).collect();
            full.push("--d-split".to_string());
            full.push(d_split.to_string());
            full.extend(cfg_args.iter().map(|s| s.to_string()));
            (label.to_string(), full)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const PASS: &str = r#"
status=PASS gpu="AMD Radeon RX 6800 XT (RADV NAVI21)" shape=128x16x1024x1024 validation=on verified=1 val_errors=0 non_finite=0 max_abs_err=0.000162 rmse=1.4e-05 median_us=487.68 min_us=485.10 max_us=492.00 tflops=17.610
"#;

    #[test]
    fn parses_pass_line() {
        let m = parse_fa_bench_output(PASS).expect("should parse");
        assert!(m.passed);
        assert_eq!(m.gpu, "AMD Radeon RX 6800 XT (RADV NAVI21)");
        assert_eq!(m.shape, "128x16x1024x1024");
        assert_eq!(m.val_errors, 0);
        assert!((m.median_us - 487.68).abs() < 1e-6);
        assert!((m.tflops - 17.610).abs() < 1e-6);
    }

    #[test]
    fn rejects_unverified_or_invalid_results() {
        for (old, new) in [
            ("verified=1", ""),
            ("verified=1", "verified=0"),
            ("verified=1", "unverified=1"),
            ("validation=on", "validation=unavailable"),
            ("val_errors=0", "val_errors=2"),
            ("non_finite=0", "non_finite=1"),
            ("1.4e-05", "NaN"),
            ("487.68", "0"),
            ("487.68", "inf"),
        ] {
            assert!(
                !parse_fa_bench_output(&PASS.replace(old, new))
                    .unwrap()
                    .passed,
                "{new}"
            );
        }
    }
}
