mod harness;
mod perf_log;
mod vulkan;

use clap::{Parser, Subcommand};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::thread;
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "vk-evolve",
    version,
    about = "Consumer-GPU Vulkan diagnostics, bottleneck profiling, and shader tuning for ggml-vulkan"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect Vulkan GPUs, drivers, ReBAR/BAR1 traps, subgroup capabilities, and local tools
    Doctor {
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Profile a ggml-vulkan workload (or parse an existing GGML_VK_PERF_LOGGER=1 log)
    Profile {
        /// Parse an existing GGML_VK_PERF_LOGGER=1 log file instead of running a command
        #[arg(long)]
        log: Option<PathBuf>,

        /// Workload label saved in exported leaderboard JSON (e.g. "whisper-large-v3-turbo-q5_0")
        #[arg(long, default_value = "custom")]
        workload: String,

        /// Maximum op families / signatures to display
        #[arg(long, default_value_t = 10)]
        top: usize,

        /// Export a leaderboard JSON file (ready for PR into results/leaderboard/)
        #[arg(long)]
        export: Option<PathBuf>,

        /// Post-run cooldown in seconds (hardware safety)
        #[arg(long, default_value_t = 2)]
        cooldown: u64,

        /// Output machine-readable JSON to stdout
        #[arg(long)]
        json: bool,

        /// Command to run with GGML_VK_PERF_LOGGER=1 (pass after `--`)
        #[arg(last = true)]
        cmd: Vec<String>,
    },

    /// Compile, Vulkan-validate, CPU-verify, and benchmark a shader candidate
    Eval {
        /// Path to candidate .comp shader (defaults to harness stock shader)
        shader: Option<PathBuf>,

        /// Harness directory under harnesses/
        #[arg(long, default_value = "flash_attn")]
        harness: String,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,

        /// Extra arguments forwarded to fa_bench (pass after `--`)
        #[arg(last = true)]
        extra_args: Vec<String>,
    },

    /// Sweep safe specialization-constant configs for a shader with cooldown pacing
    Sweep {
        /// Path to candidate .comp shader (defaults to harness stock shader)
        shader: Option<PathBuf>,

        /// Shape preset: "whisper" (64x20x1500x1500) or "llama128" (128x16x1024x1024)
        #[arg(long, default_value = "whisper")]
        shape: String,

        /// Harness directory under harnesses/
        #[arg(long, default_value = "flash_attn")]
        harness: String,

        /// Cooldown in seconds between sweep points (PSU/thermal protection)
        #[arg(long, default_value_t = 2)]
        cooldown: u64,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Serialize)]
struct ToolCheck {
    name: &'static str,
    found: bool,
}

#[derive(Serialize)]
struct DoctorReport {
    os: &'static str,
    arch: &'static str,
    vulkan: vulkan::VulkanProbe,
    tools: Vec<ToolCheck>,
}

#[derive(Serialize)]
struct LeaderboardExport {
    schema_version: u32,
    os: &'static str,
    arch: &'static str,
    workload: String,
    gpu: Option<vulkan::DeviceReport>,
    profile: perf_log::ProfileSummary,
}

fn command_exists(name: &str) -> bool {
    let path_var = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return true;
        }
        #[cfg(windows)]
        {
            let exe = dir.join(format!("{name}.exe"));
            if exe.is_file() {
                return true;
            }
        }
    }
    false
}

fn run_doctor(as_json: bool) -> ExitCode {
    let probe = vulkan::probe_vulkan();
    let tools = vec![
        ToolCheck {
            name: "glslc",
            found: command_exists("glslc"),
        },
        ToolCheck {
            name: "g++",
            found: command_exists("g++"),
        },
        ToolCheck {
            name: "cmake",
            found: command_exists("cmake"),
        },
        ToolCheck {
            name: "whisper-cli",
            found: command_exists("whisper-cli")
                || Path::new("build/whisper.cpp/build/bin/whisper-cli").is_file(),
        },
        ToolCheck {
            name: "llama-bench",
            found: command_exists("llama-bench")
                || Path::new("build/llama.cpp/build/bin/llama-bench").is_file(),
        },
    ];

    let report = DoctorReport {
        os: std::env::consts::OS,
        arch: std::env::consts::ARCH,
        vulkan: probe,
        tools,
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
        return if report.vulkan.available {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    println!("vk-evolve doctor ({}/{})", report.os, report.arch);
    println!();

    if let Some(err) = &report.vulkan.error {
        eprintln!("Vulkan error: {err}");
        return ExitCode::FAILURE;
    }

    for dev in &report.vulkan.devices {
        println!(
            "[GPU {}] {} ({} / {})",
            dev.index, dev.name, dev.vendor, dev.device_type
        );
        println!(
            "  Vulkan {} | Driver: {} {}",
            dev.api_version, dev.driver_name, dev.driver_info
        );
        println!(
            "  VRAM: {} MiB (host-visible: {} MiB) | UMA: {} | ReBAR: {}",
            dev.vram_mib,
            dev.host_visible_vram_mib,
            if dev.uma { "yes" } else { "no" },
            if dev.rebar {
                "yes"
            } else if dev.uma {
                "n/a"
            } else {
                "NO"
            }
        );
        println!(
            "  Subgroup: {} (range {}..={}) | LDS: {} KB | FP16: {} | IntDot: {} | CoopMat: {}",
            dev.subgroup_size,
            dev.min_subgroup_size,
            dev.max_subgroup_size,
            dev.shared_memory_bytes / 1024,
            if dev.fp16 { "yes" } else { "no" },
            if dev.int_dot { "yes" } else { "no" },
            if dev.coopmat { "yes" } else { "no" },
        );
        for w in &dev.warnings {
            println!("  [WARN] {w}");
        }
        for t in &dev.tips {
            println!("  [TIP]  {t}");
        }
        println!();
    }

    print!("Tools:");
    for t in &report.tools {
        print!(" {}={}", t.name, if t.found { "ok" } else { "missing" });
    }
    println!();

    ExitCode::SUCCESS
}

fn run_profile(
    log: Option<PathBuf>,
    workload: String,
    top: usize,
    export: Option<PathBuf>,
    cooldown: u64,
    as_json: bool,
    cmd: Vec<String>,
) -> ExitCode {
    let raw_log = if let Some(path) = log {
        match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed to read log {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        }
    } else if !cmd.is_empty() {
        let mut child = Command::new(&cmd[0]);
        child.args(&cmd[1..]).env("GGML_VK_PERF_LOGGER", "1");
        let output = match child.output() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("Failed to run `{}`: {e}", cmd[0]);
                return ExitCode::FAILURE;
            }
        };
        if cooldown > 0 {
            thread::sleep(Duration::from_secs(cooldown));
        }
        if !output.status.success() {
            eprintln!(
                "Command exited with {}:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
            return ExitCode::FAILURE;
        }
        format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    } else {
        eprintln!("Provide either --log <file> or a command after `--`.");
        return ExitCode::FAILURE;
    };

    let summary = perf_log::parse_perf_log(&raw_log);
    if summary.blocks == 0 {
        eprintln!(
            "No `Vulkan Timings:` blocks found. Make sure the workload ran with GGML_VK_PERF_LOGGER=1 on a Vulkan-enabled build."
        );
        return ExitCode::FAILURE;
    }

    if let Some(export_path) = &export {
        let probe = vulkan::probe_vulkan();
        let entry = LeaderboardExport {
            schema_version: 1,
            os: std::env::consts::OS,
            arch: std::env::consts::ARCH,
            workload: workload.clone(),
            gpu: probe.devices.into_iter().next(),
            profile: summary.clone(),
        };
        if let Some(parent) = export_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        match serde_json::to_string_pretty(&entry) {
            Ok(json_str) => {
                if let Err(e) = fs::write(export_path, json_str) {
                    eprintln!("Failed to write {}: {e}", export_path.display());
                    return ExitCode::FAILURE;
                }
            }
            Err(e) => {
                eprintln!("Failed to serialize export: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).unwrap_or_default()
        );
        return ExitCode::SUCCESS;
    }

    println!(
        "vk-evolve profile | workload={} | blocks={} | total_gpu={:.2} ms",
        workload, summary.blocks, summary.total_gpu_ms
    );
    println!();
    println!(
        "{:<22} {:>8} {:>10} {:>10} {:>10} {:>12}",
        "Op Family", "Share", "Total ms", "Dispatches", "Avg us", "Peak GFLOPS"
    );
    println!("{}", "-".repeat(78));
    for op in summary.by_family.iter().take(top) {
        let gflops = op
            .max_gflops
            .map(|g| format!("{g:.1}"))
            .unwrap_or_else(|| "-".to_string());
        println!(
            "{:<22} {:>7.1}% {:>10.2} {:>10} {:>10.1} {:>12}",
            op.name,
            op.share_pct,
            op.total_us / 1000.0,
            op.dispatches,
            op.avg_us,
            gflops
        );
    }

    if !summary.hints.is_empty() {
        println!();
        for h in &summary.hints {
            println!("[HINT] {h}");
        }
    }

    if let Some(export_path) = export {
        println!("\nExported leaderboard entry -> {}", export_path.display());
    }

    ExitCode::SUCCESS
}

fn run_eval_cmd(
    shader: Option<PathBuf>,
    harness_name: String,
    as_json: bool,
    extra_args: Vec<String>,
) -> ExitCode {
    let script = PathBuf::from("harnesses").join(&harness_name).join("eval.sh");
    match harness::run_eval(&script, shader.as_deref(), &extra_args) {
        Ok((m, _raw)) => {
            if as_json {
                println!("{}", serde_json::to_string_pretty(&m).unwrap_or_default());
            } else {
                println!(
                    "status={} | gpu={} | shape={} | val={} (err={}) | non_finite={} | max_err={:.3e} | median={:.2} us ({:.2} TFLOPS)",
                    if m.passed { "PASS" } else { "FAIL" },
                    m.gpu,
                    m.shape,
                    m.validation,
                    m.val_errors,
                    m.non_finite,
                    m.max_abs_err,
                    m.median_us,
                    m.tflops
                );
            }
            if m.passed {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(e) => {
            eprintln!("eval failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_sweep_cmd(
    shader: Option<PathBuf>,
    shape: String,
    harness_name: String,
    cooldown: u64,
    as_json: bool,
) -> ExitCode {
    let script = PathBuf::from("harnesses").join(&harness_name).join("eval.sh");
    let grid = harness::default_fa_sweep_grid(&shape);
    let mut results = Vec::with_capacity(grid.len());

    for (idx, (label, args)) in grid.into_iter().enumerate() {
        if idx > 0 && cooldown > 0 {
            thread::sleep(Duration::from_secs(cooldown));
        }
        match harness::run_eval(&script, shader.as_deref(), &args) {
            Ok((m, _)) => results.push(harness::SweepCandidate {
                label,
                args,
                metrics: Some(m),
                error: None,
            }),
            Err(e) => results.push(harness::SweepCandidate {
                label,
                args,
                metrics: None,
                error: Some(e),
            }),
        }
    }

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&results).unwrap_or_default()
        );
        return ExitCode::SUCCESS;
    }

    let baseline_us = results
        .first()
        .and_then(|r| r.metrics.as_ref())
        .filter(|m| m.passed)
        .map(|m| m.median_us);

    results.sort_by(|a, b| {
        let ta = a
            .metrics
            .as_ref()
            .filter(|m| m.passed)
            .map(|m| m.median_us)
            .unwrap_or(f64::INFINITY);
        let tb = b
            .metrics
            .as_ref()
            .filter(|m| m.passed)
            .map(|m| m.median_us)
            .unwrap_or(f64::INFINITY);
        ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
    });

    println!("vk-evolve sweep | harness={harness_name} | shape={shape}");
    println!();
    println!(
        "{:<48} {:>6} {:>11} {:>9} {:>8}",
        "Config", "Status", "Median us", "TFLOPS", "Speedup"
    );
    println!("{}", "-".repeat(86));
    for r in &results {
        if let Some(m) = &r.metrics {
            let speedup = match (m.passed, baseline_us) {
                (true, Some(base)) if m.median_us > 0.0 => format!("{:.2}x", base / m.median_us),
                _ => "-".to_string(),
            };
            println!(
                "{:<48} {:>6} {:>11.2} {:>9.2} {:>8}",
                r.label,
                if m.passed { "PASS" } else { "FAIL" },
                m.median_us,
                m.tflops,
                speedup
            );
        } else {
            println!("{:<48} {:>6} {:>11} {:>9} {:>8}", r.label, "ERR", "-", "-", "-");
        }
    }

    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor { json } => run_doctor(json),
        Commands::Profile {
            log,
            workload,
            top,
            export,
            cooldown,
            json,
            cmd,
        } => run_profile(log, workload, top, export, cooldown, json, cmd),
        Commands::Eval {
            shader,
            harness,
            json,
            extra_args,
        } => run_eval_cmd(shader, harness, json, extra_args),
        Commands::Sweep {
            shader,
            shape,
            harness,
            cooldown,
            json,
        } => run_sweep_cmd(shader, shape, harness, cooldown, json),
    }
}
