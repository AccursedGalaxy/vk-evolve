mod bench;
mod checkout;
mod harness;
mod leaderboard;
mod perf_log;
mod recommend;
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

    /// Match this GPU against verified ggml-vulkan patches and known bottlenecks
    Recommend(RecommendArgs),

    /// Run the standard llama.cpp Vulkan benchmark (or import stock llama-bench JSON)
    Bench(Box<BenchArgs>),

    /// Experimental Voxtype replay on Linux AMD GPUs (run from project or release root)
    Voxtype {
        /// Local Voxtype executable to compare against voxtype on PATH
        #[arg(long)]
        candidate: PathBuf,

        /// Mono 16 kHz PCM16 WAV
        #[arg(required_unless_present = "saved", conflicts_with = "saved")]
        audio: Option<PathBuf>,

        /// Directory of saved recording pairs
        #[arg(long)]
        saved: Option<PathBuf>,

        /// Paired runs per clip, alternating order
        #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=3))]
        pairs: u8,

        /// Detect the language or use fixed English to skip detection
        #[arg(long, default_value = "auto", value_parser = ["auto", "en"])]
        language: String,
    },

    /// Compare saved llama-bench JSON files from the same commit, offline
    Compare {
        stock: PathBuf,
        patched: PathBuf,
        /// Include a second run in the opposite order
        #[arg(long, action = clap::ArgAction::Set, num_args = 2, value_names = ["PATCHED", "STOCK"])]
        reverse: Vec<PathBuf>,
        /// Print machine-readable results
        #[arg(long)]
        json: bool,
    },

    /// Profile a ggml-vulkan workload (or parse an existing GGML_VK_PERF_LOGGER=1 log)
    Profile(ProfileArgs),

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

        /// Extra arguments for fa_bench. Use `-- --iters 0` to check correctness without timing.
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

    /// Validate leaderboard JSON entries or render results/leaderboard/README.md
    Leaderboard {
        #[command(subcommand)]
        action: LeaderboardAction,
    },
}

#[derive(clap::Args)]
struct RecommendArgs {
    /// Vulkan GPU index to target (from `vk-evolve doctor`)
    #[arg(long)]
    gpu: Option<usize>,

    /// Filter recommendations to one target repo (e.g. "llama.cpp" or "whisper.cpp")
    #[arg(long)]
    repo: Option<String>,

    /// Check patches against this Git working tree without changing it
    #[arg(long, requires = "repo")]
    checkout: Option<PathBuf>,

    /// Read saved doctor --json output instead of probing the local GPU
    #[arg(long)]
    doctor_json: Option<PathBuf>,

    /// Optional GGML_VK_PERF_LOGGER=1 log file to rank patches by measured slow ops
    #[arg(long)]
    profile_log: Option<PathBuf>,

    /// Ignore the first N timing blocks in the profile log
    #[arg(long, requires = "profile_log")]
    skip_blocks: Option<usize>,

    /// Optional path to a custom patches/manifest.json (defaults to the embedded manifest)
    #[arg(long)]
    manifest: Option<PathBuf>,

    /// Output machine-readable JSON
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct BenchArgs {
    /// Import an existing stock `llama-bench -o json` file instead of running llama-bench
    #[arg(long)]
    from_json: Option<PathBuf>,

    /// Optional `GGML_VK_PERF_LOGGER=1` log file to attach when using --from-json
    #[arg(long)]
    perf_log: Option<PathBuf>,

    /// Path to a local llama-bench binary (skips pinned release download)
    #[arg(long)]
    llama_bench: Option<PathBuf>,

    /// Path to a second (candidate) llama-bench binary for back-to-back A/B comparison
    #[arg(long)]
    compare: Option<PathBuf>,

    /// Path to a local GGUF model (skips Qwen2.5-3B-Instruct-Q4_K_M download)
    #[arg(long)]
    model: Option<PathBuf>,

    /// Workload label saved in exported JSON
    #[arg(long, default_value = bench::DEFAULT_WORKLOAD)]
    workload: String,

    /// Vulkan GPU index to benchmark (from `vk-evolve doctor`)
    #[arg(long)]
    gpu: Option<usize>,

    /// Repetitions per llama-bench test (-r)
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    reps: u32,

    /// Delay in seconds between llama-bench tests (--delay, thermal/PSU safety)
    #[arg(long, default_value_t = 1)]
    delay: u32,

    /// Cooldown in seconds between throughput and perf-logger runs
    #[arg(long, default_value_t = 2)]
    cooldown: u64,

    /// Skip the 1-rep GGML_VK_PERF_LOGGER=1 op-breakdown pass
    #[arg(long)]
    no_profile: bool,

    /// Do not download llama-bench or the model if missing from cache
    #[arg(long)]
    no_download: bool,

    /// Override cache directory for downloaded llama.cpp release and model
    #[arg(long)]
    cache_dir: Option<PathBuf>,

    /// Export path for leaderboard JSON (or A/B comparison JSON with --compare, not a leaderboard entry)
    #[arg(long)]
    export: Option<PathBuf>,

    /// OS label when importing with --from-json (e.g. linux, windows)
    #[arg(long)]
    os: Option<String>,

    /// Architecture label when importing with --from-json (e.g. x86_64, aarch64)
    #[arg(long)]
    arch: Option<String>,

    /// Driver version string when importing with --from-json (e.g. "Mesa 26.2.5")
    #[arg(long)]
    driver: Option<String>,

    /// Override GPU name when importing with --from-json (defaults to gpu_info from JSON)
    #[arg(long)]
    gpu_name: Option<String>,

    /// Add a contributor's hardware note below the leaderboard table
    #[arg(long, requires = "from_json")]
    hardware_note: Option<String>,

    /// Print the exported JSON entry to stdout
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ProfileArgs {
    /// Parse an existing GGML_VK_PERF_LOGGER=1 log file instead of running a command
    #[arg(long)]
    log: Option<PathBuf>,

    /// Ignore the first N timing blocks, for example prompt and warmup blocks
    #[arg(long, default_value_t = 0, conflicts_with = "export")]
    skip_blocks: usize,

    /// Workload label saved in exported leaderboard JSON (e.g. "whisper-large-v3-turbo-q5_0")
    #[arg(long, default_value = "custom")]
    workload: String,

    /// Maximum op families / signatures to display
    #[arg(long, default_value_t = 10)]
    top: usize,

    /// Export a leaderboard JSON file (ready for PR into results/leaderboard/)
    #[arg(long)]
    export: Option<PathBuf>,

    /// Vulkan GPU index to attach to exported leaderboard JSON (from `vk-evolve doctor`)
    #[arg(long)]
    gpu: Option<usize>,

    /// Post-run cooldown in seconds (hardware safety)
    #[arg(long, default_value_t = 2)]
    cooldown: u64,

    /// Output machine-readable JSON to stdout
    #[arg(long)]
    json: bool,

    /// Command to run with GGML_VK_PERF_LOGGER=1 (pass after `--`)
    #[arg(last = true)]
    cmd: Vec<String>,
}

#[derive(Subcommand)]
enum LeaderboardAction {
    /// Validate leaderboard JSON files in a directory
    Validate {
        /// Directory containing leaderboard JSON files
        #[arg(long, default_value = "results/leaderboard")]
        dir: PathBuf,

        /// Fail if README.md differs from the rendered table
        #[arg(long)]
        check_readme: bool,
    },

    /// Regenerate README.md from leaderboard JSON files
    Render {
        /// Directory containing leaderboard JSON files
        #[arg(long, default_value = "results/leaderboard")]
        dir: PathBuf,

        /// Output markdown path (defaults to <dir>/README.md)
        #[arg(long)]
        out: Option<PathBuf>,

        /// Exit non-zero if the rendered output differs from the existing file
        #[arg(long)]
        check: bool,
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
        let arch_suffix = dev
            .architecture
            .as_deref()
            .map(|a| format!(" | Arch: {a}"))
            .unwrap_or_default();
        println!(
            "  Subgroup: {} (range {}..={}) | LDS: {} KB | FP16: {} | IntDot: {} | CoopMat: {} | BF16: {}{}",
            dev.subgroup_size,
            dev.min_subgroup_size,
            dev.max_subgroup_size,
            dev.shared_memory_bytes / 1024,
            if dev.fp16 { "yes" } else { "no" },
            if dev.int_dot { "yes" } else { "no" },
            if dev.coopmat { "yes" } else { "no" },
            match dev.bf16 {
                Some(true) => "yes",
                Some(false) => "no",
                None => "unknown",
            },
            arch_suffix,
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

fn run_profile(args: ProfileArgs) -> ExitCode {
    let ProfileArgs {
        log,
        skip_blocks,
        workload,
        top,
        export,
        gpu,
        cooldown,
        json: as_json,
        cmd,
    } = args;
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

    let summary = perf_log::parse_after_blocks(&raw_log, skip_blocks);
    if summary.by_signature.is_empty() {
        eprintln!(
            "No Vulkan timing blocks left. Check --skip-blocks and GGML_VK_PERF_LOGGER=1."
        );
        return ExitCode::FAILURE;
    }

    if let Some(export_path) = &export {
        let probe = vulkan::probe_vulkan();
        let visible_env = std::env::var("GGML_VK_VISIBLE_DEVICES").ok();
        let selected_gpu = match leaderboard::select_export_gpu(
            &probe.devices,
            gpu,
            visible_env.as_deref(),
        ) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };
        let entry = leaderboard::LeaderboardEntry {
            schema_version: leaderboard::SCHEMA_VERSION,
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            workload: workload.clone(),
            gpu: selected_gpu,
            gpu_name: None,
            driver: None,
            hardware_note: None,
            bench: None,
            profile: Some(leaderboard::trim_profile_for_export(summary.clone())),
        };
        if let Some(parent) = export_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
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

    if summary.by_signature.iter().any(|op| op.name.contains(' ')) {
        println!("\n   Share    Total ms   Dispatches  Operation and shape");
        for op in summary.by_signature.iter().take(top) {
            println!(
                "{:>7.1}% {:>11.2} {:>12}  {}",
                op.share_pct, op.total_us / 1000.0, op.dispatches, op.name
            );
        }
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
                print!(
                    "status={} | gpu={} | shape={} | verified={} | val={} (err={}) | non_finite={} | max_err={:.3e}",
                    m.status,
                    m.gpu,
                    m.shape,
                    m.verified,
                    m.validation,
                    m.val_errors,
                    m.non_finite,
                    m.max_abs_err
                );
                if m.verification_only {
                    println!(" | verification only");
                } else {
                    println!(" | median={:.2} us ({:.2} TFLOPS)", m.median_us, m.tflops);
                }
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

    let baseline_us = results
        .first()
        .and_then(|r| r.metrics.as_ref())
        .filter(|m| m.passed)
        .map(|m| m.median_us);

    if baseline_us.is_none() {
        eprintln!("The baseline failed verification. Speedups are unavailable.");
    }
    let outcome = if results
        .iter()
        .any(|r| r.metrics.as_ref().is_some_and(|m| m.passed))
    {
        ExitCode::SUCCESS
    } else {
        eprintln!("No candidate passed verification.");
        ExitCode::FAILURE
    };
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&results).unwrap_or_default()
        );
        return outcome;
    }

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

    outcome
}

fn run_leaderboard_cmd(action: LeaderboardAction) -> ExitCode {
    match action {
        LeaderboardAction::Validate { dir, check_readme } => {
            let entries = match leaderboard::load_and_validate_dir(&dir) {
                Ok(e) => e,
                Err(errs) => {
                    for err in errs {
                        eprintln!("error: {err}");
                    }
                    return ExitCode::FAILURE;
                }
            };

            if check_readme {
                let readme_path = dir.join("README.md");
                let expected = leaderboard::render_readme(&entries);
                let actual = fs::read_to_string(&readme_path).unwrap_or_default();
                if actual != expected {
                    eprintln!(
                        "error: {} is out of date; run `vk-evolve leaderboard render --dir {}`",
                        readme_path.display(),
                        dir.display()
                    );
                    return ExitCode::FAILURE;
                }
            }

            println!(
                "Validated {} leaderboard {} in {}",
                entries.len(),
                if entries.len() == 1 { "entry" } else { "entries" },
                dir.display()
            );
            ExitCode::SUCCESS
        }
        LeaderboardAction::Render { dir, out, check } => {
            let entries = match leaderboard::load_and_validate_dir(&dir) {
                Ok(e) => e,
                Err(errs) => {
                    for err in errs {
                        eprintln!("error: {err}");
                    }
                    return ExitCode::FAILURE;
                }
            };

            let target = out.unwrap_or_else(|| dir.join("README.md"));
            let rendered = leaderboard::render_readme(&entries);

            if check {
                let actual = fs::read_to_string(&target).unwrap_or_default();
                if actual != rendered {
                    eprintln!(
                        "error: {} differs from rendered leaderboard; run `vk-evolve leaderboard render --dir {}`",
                        target.display(),
                        dir.display()
                    );
                    return ExitCode::FAILURE;
                }
                println!(
                    "{} is up to date ({} {}).",
                    target.display(),
                    entries.len(),
                    if entries.len() == 1 { "entry" } else { "entries" }
                );
                return ExitCode::SUCCESS;
            }

            if let Some(parent) = target.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = fs::create_dir_all(parent);
            }
            if let Err(e) = fs::write(&target, rendered) {
                eprintln!("Failed to write {}: {e}", target.display());
                return ExitCode::FAILURE;
            }
            println!(
                "Rendered {} ({} {}).",
                target.display(),
                entries.len(),
                if entries.len() == 1 { "entry" } else { "entries" }
            );
            ExitCode::SUCCESS
        }
    }
}

fn run_bench_compare(args: BenchArgs) -> ExitCode {
    let candidate_bin = args.compare.as_deref().unwrap();
    if !candidate_bin.is_file() {
        eprintln!(
            "Candidate llama-bench binary not found at {}",
            candidate_bin.display()
        );
        return ExitCode::FAILURE;
    }

    let probe = vulkan::probe_vulkan();
    if let Some(err) = &probe.error {
        eprintln!("Vulkan error: {err}");
        return ExitCode::FAILURE;
    }
    let visible_env = std::env::var("GGML_VK_VISIBLE_DEVICES").ok();
    let selected_gpu = match leaderboard::select_export_gpu(
        &probe.devices,
        args.gpu,
        visible_env.as_deref(),
    ) {
        Ok(Some(g)) => g,
        Ok(None) => {
            eprintln!("No Vulkan GPU detected.");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };

    let cache_dir = args.cache_dir.clone().unwrap_or_else(bench::default_cache_dir);
    let baseline_bin =
        match bench::resolve_llama_bench(args.llama_bench.as_deref(), &cache_dir, !args.no_download)
        {
            Ok(p) => p,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };
    let model_path = match bench::resolve_model(args.model.as_deref(), &cache_dir, !args.no_download)
    {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };

    let need_dev_arg = args.gpu.is_some() || probe.devices.len() > 1;
    let baseline_dev_arg = if need_dev_arg {
        match bench::resolve_llama_device_arg(&baseline_bin, &selected_gpu.name) {
            Ok(dev) => Some(dev),
            Err(e) => {
                eprintln!("Baseline device selection failed. {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let candidate_dev_arg = if need_dev_arg {
        match bench::resolve_llama_device_arg(candidate_bin, &selected_gpu.name) {
            Ok(dev) => Some(dev),
            Err(e) => {
                eprintln!("Candidate device selection failed. {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    if !args.json {
        eprintln!(
            "Running A/B llama-bench on [GPU {}] {} ({} {})...",
            selected_gpu.index,
            selected_gpu.name,
            selected_gpu.driver_name,
            selected_gpu.driver_info
        );
        eprintln!("  baseline:  {}", baseline_bin.display());
        eprintln!("  candidate: {}", candidate_bin.display());
        eprintln!("  model:     {}", model_path.display());
        if let Some(dev) = &baseline_dev_arg {
            eprintln!("  device:    {dev}");
        }
        eprintln!("Step 1/2: running baseline...");
    }

    let base_power_profile = bench::detect_power_profile(&selected_gpu);
    let base_raw = match bench::run_llama_bench_json(
        &baseline_bin,
        &model_path,
        baseline_dev_arg.as_deref(),
        args.reps,
        args.delay,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Baseline run failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let baseline = match bench::parse_llama_bench_json(
        &base_raw,
        "vk-evolve-bench-compare",
        base_power_profile,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Baseline JSON parse failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    if args.cooldown > 0 {
        if !args.json {
            eprintln!("Cooling down {}s before candidate run...", args.cooldown);
        }
        thread::sleep(Duration::from_secs(args.cooldown));
    }

    if !args.json {
        eprintln!("Step 2/2: running candidate...");
    }

    let cand_power_profile = bench::detect_power_profile(&selected_gpu);
    let cand_raw = match bench::run_llama_bench_json(
        candidate_bin,
        &model_path,
        candidate_dev_arg.as_deref(),
        args.reps,
        args.delay,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Candidate run failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let candidate = match bench::parse_llama_bench_json(
        &cand_raw,
        "vk-evolve-bench-compare",
        cand_power_profile,
    ) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Candidate JSON parse failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    let rows = match bench::compare_summaries(&baseline, &candidate) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };

    let comparison = bench::BenchComparison {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        gpu: selected_gpu,
        baseline_binary: baseline_bin.display().to_string(),
        candidate_binary: candidate_bin.display().to_string(),
        reps: args.reps,
        delay_secs: args.delay,
        baseline,
        candidate,
        rows,
    };

    if let Some(export_path) = &args.export {
        if let Some(parent) = export_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }
        match serde_json::to_string_pretty(&comparison) {
            Ok(json_str) => {
                if let Err(e) = fs::write(export_path, json_str) {
                    eprintln!("Failed to write {}: {e}", export_path.display());
                    return ExitCode::FAILURE;
                }
            }
            Err(e) => {
                eprintln!("Failed to serialize comparison: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&comparison).unwrap_or_default()
        );
        return ExitCode::SUCCESS;
    }

    println!(
        "vk-evolve bench --compare | {} | {} {}",
        comparison.gpu.name, comparison.gpu.driver_name, comparison.gpu.driver_info
    );
    println!(
        "  baseline:  {} ({})",
        comparison.baseline.build_commit, comparison.baseline_binary
    );
    println!(
        "  candidate: {} ({})",
        comparison.candidate.build_commit, comparison.candidate_binary
    );
    println!("  model:     {}", comparison.baseline.model_type);
    if comparison.baseline.power_profile != comparison.candidate.power_profile {
        println!(
            "  [WARN] Power profile changed between runs: baseline={:?}, candidate={:?}",
            comparison.baseline.power_profile, comparison.candidate.power_profile
        );
    } else if let Some(pp) = &comparison.baseline.power_profile {
        println!("  power:     {pp}");
    }
    println!();
    println!(
        "{:<16} {:>15} {:>16} {:>10} {:>9}",
        "Test", "Baseline (t/s)", "Candidate (t/s)", "Delta", "Speedup"
    );
    println!("{}", "-".repeat(70));
    for r in &comparison.rows {
        println!(
            "{:<16} {:>15.2} {:>16.2} {:>+9.2}% {:>8.2}x",
            r.test, r.baseline_avg_ts, r.candidate_avg_ts, r.delta_pct, r.speedup
        );
    }

    println!();
    println!("Markdown summary (copy/paste into upstream PRs or issues):");
    println!();
    print!("{}", bench::format_compare_markdown(&comparison));

    if let Some(export_path) = &args.export {
        println!();
        println!("Saved comparison JSON -> {}", export_path.display());
    }

    ExitCode::SUCCESS
}

fn run_bench(args: BenchArgs) -> ExitCode {
    if args.compare.is_some() {
        if args.from_json.is_some() {
            eprintln!("Cannot combine --compare with --from-json.");
            return ExitCode::FAILURE;
        }
        return run_bench_compare(args);
    }

    let entry = if let Some(json_path) = &args.from_json {
        let raw_json = match fs::read_to_string(json_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed to read {}: {e}", json_path.display());
                return ExitCode::FAILURE;
            }
        };
        let summary = match bench::parse_llama_bench_json(&raw_json, "llama-bench-import", None) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };
        let gpu_name = args
            .gpu_name
            .clone()
            .or_else(|| summary.gpu_info.clone())
            .unwrap_or_default();
        if gpu_name.trim().is_empty() {
            eprintln!("GPU name not found in JSON; pass --gpu-name <name>.");
            return ExitCode::FAILURE;
        }
        let driver = match &args.driver {
            Some(d) if !d.trim().is_empty() => d.trim().to_string(),
            _ => {
                eprintln!(
                    "Pass --driver <version> when importing with --from-json (e.g. --driver \"Mesa 26.2.5\")."
                );
                return ExitCode::FAILURE;
            }
        };
        let profile = if let Some(log_path) = &args.perf_log {
            let raw_log = match fs::read_to_string(log_path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("Failed to read perf log {}: {e}", log_path.display());
                    return ExitCode::FAILURE;
                }
            };
            let parsed = perf_log::parse_perf_log(&raw_log);
            if parsed.blocks == 0 {
                eprintln!("No `Vulkan Timings:` blocks found in {}", log_path.display());
                return ExitCode::FAILURE;
            }
            Some(leaderboard::trim_profile_for_export(parsed))
        } else {
            None
        };

        leaderboard::LeaderboardEntry {
            schema_version: leaderboard::BENCH_SCHEMA_VERSION,
            os: args
                .os
                .clone()
                .unwrap_or_else(|| std::env::consts::OS.to_string()),
            arch: args
                .arch
                .clone()
                .unwrap_or_else(|| std::env::consts::ARCH.to_string()),
            workload: args.workload.clone(),
            gpu: None,
            gpu_name: Some(gpu_name),
            driver: Some(driver),
            hardware_note: args.hardware_note,
            bench: Some(summary),
            profile,
        }
    } else {
        let probe = vulkan::probe_vulkan();
        if let Some(err) = &probe.error {
            eprintln!("Vulkan error: {err}");
            return ExitCode::FAILURE;
        }
        let visible_env = std::env::var("GGML_VK_VISIBLE_DEVICES").ok();
        let selected_gpu = match leaderboard::select_export_gpu(
            &probe.devices,
            args.gpu,
            visible_env.as_deref(),
        ) {
            Ok(Some(g)) => g,
            Ok(None) => {
                eprintln!("No Vulkan GPU detected.");
                return ExitCode::FAILURE;
            }
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };

        let cache_dir = args.cache_dir.clone().unwrap_or_else(bench::default_cache_dir);
        let llama_bin =
            match bench::resolve_llama_bench(args.llama_bench.as_deref(), &cache_dir, !args.no_download) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };
        let model_path =
            match bench::resolve_model(args.model.as_deref(), &cache_dir, !args.no_download) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };

        let dev_arg = if args.gpu.is_some() || probe.devices.len() > 1 {
            match bench::resolve_llama_device_arg(&llama_bin, &selected_gpu.name) {
                Ok(dev) => Some(dev),
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            None
        };

        if !args.json {
            eprintln!(
                "Running llama-bench on [GPU {}] {} ({} {})...",
                selected_gpu.index,
                selected_gpu.name,
                selected_gpu.driver_name,
                selected_gpu.driver_info
            );
            eprintln!("  binary: {}", llama_bin.display());
            eprintln!("  model:  {}", model_path.display());
            if let Some(dev) = &dev_arg {
                eprintln!("  device: {dev}");
            }
        }

        let raw_json = match bench::run_llama_bench_json(
            &llama_bin,
            &model_path,
            dev_arg.as_deref(),
            args.reps,
            args.delay,
        ) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };

        let power_profile = bench::detect_power_profile(&selected_gpu);
        let summary =
            match bench::parse_llama_bench_json(&raw_json, "vk-evolve-bench", power_profile) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            };

        let profile = if args.no_profile {
            None
        } else {
            if args.cooldown > 0 {
                thread::sleep(Duration::from_secs(args.cooldown));
            }
            if !args.json {
                eprintln!("Running 1-rep GGML_VK_PERF_LOGGER=1 op-breakdown pass...");
            }
            match bench::run_llama_bench_perf_log(&llama_bin, &model_path, dev_arg.as_deref()) {
                Ok(raw_log) => {
                    let parsed = perf_log::parse_perf_log(&raw_log);
                    if parsed.blocks > 0 {
                        Some(leaderboard::trim_profile_for_export(parsed))
                    } else {
                        eprintln!(
                            "Warning: perf-logger pass produced no `Vulkan Timings:` blocks; continuing without op profile."
                        );
                        None
                    }
                }
                Err(e) => {
                    eprintln!("Warning: perf-logger pass failed ({e}); continuing without op profile.");
                    None
                }
            }
        };

        leaderboard::LeaderboardEntry {
            schema_version: leaderboard::BENCH_SCHEMA_VERSION,
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            workload: args.workload.clone(),
            gpu: Some(selected_gpu),
            gpu_name: None,
            driver: None,
            hardware_note: None,
            bench: Some(summary),
            profile,
        }
    };

    let errs = leaderboard::validate_entry(&entry);
    if !errs.is_empty() {
        for err in errs {
            eprintln!("Validation error: {err}");
        }
        return ExitCode::FAILURE;
    }

    let export_path = args.export.unwrap_or_else(|| {
        let name = entry
            .gpu
            .as_ref()
            .map(|g| g.name.as_str())
            .or(entry.gpu_name.as_deref())
            .unwrap_or("gpu");
        let drv = entry
            .gpu
            .as_ref()
            .map(|g| g.driver_name.as_str())
            .or(entry.driver.as_deref());
        PathBuf::from(leaderboard::slugify_filename(name, drv, "llama"))
    });

    if let Some(parent) = export_path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }

    let json_str = match serde_json::to_string_pretty(&entry) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Failed to serialize benchmark result: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = fs::write(&export_path, &json_str) {
        eprintln!("Failed to write {}: {e}", export_path.display());
        return ExitCode::FAILURE;
    }

    if args.json {
        println!("{json_str}");
        return ExitCode::SUCCESS;
    }

    let bench_summary = entry.bench.as_ref().unwrap();
    let gpu_label = entry
        .gpu
        .as_ref()
        .map(|g| g.name.as_str())
        .or(entry.gpu_name.as_deref())
        .unwrap_or("Unknown GPU");
    println!(
        "vk-evolve bench | {} | build={} | model={}",
        gpu_label, bench_summary.build_commit, bench_summary.model_type
    );
    if let Some(pp) = &bench_summary.power_profile {
        println!("Power profile: {pp}");
    }
    println!();
    println!("{:<16} {:>12} {:>10} {:>8}", "Test", "Avg (t/s)", "Stddev", "Samples");
    println!("{}", "-".repeat(50));
    for t in &bench_summary.tests {
        println!(
            "{:<16} {:>12.2} {:>10.2} {:>8}",
            t.test, t.avg_ts, t.stddev_ts, t.samples
        );
    }

    if let Some(prof) = &entry.profile {
        println!();
        println!("Top bottleneck ops (1-rep GGML_VK_PERF_LOGGER=1, total {:.2} ms):", prof.total_gpu_ms);
        for op in prof.by_family.iter().take(5) {
            println!("  {:<18} {:>5.1}% ({:.2} ms)", op.name, op.share_pct, op.total_us / 1000.0);
        }
    }

    println!();
    println!("Saved shareable result -> {}", export_path.display());
    println!("Share without git: https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml");
    println!("Or open a PR adding {} to results/leaderboard/.", export_path.display());

    ExitCode::SUCCESS
}

#[derive(serde::Deserialize)]
struct SavedDoctor {
    os: String,
    arch: String,
    vulkan: vulkan::VulkanProbe,
}

fn run_recommend(args: RecommendArgs) -> ExitCode {
    let SavedDoctor {
        os,
        arch,
        vulkan: probe,
    } = if let Some(path) = &args.doctor_json {
        match fs::File::open(path)
            .map_err(|e| e.to_string())
            .and_then(|f| serde_json::from_reader(f).map_err(|e| e.to_string()))
        {
            Ok(saved) => saved,
            Err(e) => {
                eprintln!("Cannot read doctor report {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        }
    } else {
        SavedDoctor {
            os: std::env::consts::OS.into(),
            arch: std::env::consts::ARCH.into(),
            vulkan: vulkan::probe_vulkan(),
        }
    };
    if !probe.available {
        eprintln!(
            "Vulkan error: {}",
            probe
                .error
                .unwrap_or_else(|| "No Vulkan devices found.".to_string())
        );
        return ExitCode::FAILURE;
    }

    let visible_env = if args.doctor_json.is_some() {
        None
    } else {
        std::env::var("GGML_VK_VISIBLE_DEVICES").ok()
    };
    let gpu = match leaderboard::select_export_gpu(&probe.devices, args.gpu, visible_env.as_deref())
    {
        Ok(Some(g)) => g,
        Ok(None) => {
            eprintln!("No Vulkan GPU available.");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };

    let manifest = match recommend::load_manifest(args.manifest.as_deref()) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };

    let profile = if let Some(log_path) = &args.profile_log {
        let raw = match fs::read_to_string(log_path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Failed to read profile log {}: {e}", log_path.display());
                return ExitCode::FAILURE;
            }
        };
        let summary = perf_log::parse_after_blocks(&raw, args.skip_blocks.unwrap_or(0));
        if summary.by_signature.is_empty() {
            eprintln!(
                "No timings left in {}. Check --skip-blocks and GGML_VK_PERF_LOGGER=1.",
                log_path.display()
            );
            return ExitCode::FAILURE;
        }
        Some(summary)
    } else {
        None
    };

    let mut report = recommend::build_recommendation(
        &gpu,
        &os,
        &arch,
        &manifest,
        args.repo.as_deref(),
        profile.as_ref(),
        args.doctor_json.as_deref(),
    );
    if let Some(root) = &args.checkout
        && let Err(e) = recommend::check_checkout(
            &mut report,
            &manifest,
            args.manifest.as_deref(),
            root,
            profile.as_ref(),
        )
    {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        );
    } else {
        recommend::print_human(&report);
    }

    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor { json } => run_doctor(json),
        Commands::Recommend(args) => run_recommend(args),
        Commands::Bench(args) => run_bench(*args),
        Commands::Voxtype {
            candidate,
            audio,
            saved,
            pairs,
            language,
        } => {
            if !cfg!(target_os = "linux") {
                eprintln!("Voxtype replay needs Linux AMD GPU memory counters.");
                return ExitCode::FAILURE;
            }
            let script = Path::new("benchmarks/voxtype.py");
            if !script.is_file() || !Path::new("benchmarks/safe_gpu_run.sh").is_file() {
                eprintln!("Run this command from the vk-evolve project or release root.");
                return ExitCode::FAILURE;
            }
            let mut cmd = Command::new("python3");
            cmd.arg("-I")
                .arg(script)
                .arg("--candidate")
                .arg(candidate)
                .arg("--pairs")
                .arg(pairs.to_string())
                .arg("--language")
                .arg(language);
            if let Some(dir) = saved {
                cmd.arg("--saved").arg(dir);
            } else {
                cmd.arg("--").args(audio);
            }
            match cmd.status() {
                Ok(status) if status.success() => ExitCode::SUCCESS,
                Ok(_) => ExitCode::FAILURE,
                Err(e) => {
                    eprintln!("Could not start the Python 3 replay benchmark. {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Commands::Compare {
            stock,
            patched,
            reverse,
            json,
        } => match bench::compare_files(&stock, &patched, &reverse, json) {
            Ok(output) => {
                println!("{output}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
        Commands::Profile(args) => run_profile(args),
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
        Commands::Leaderboard { action } => run_leaderboard_cmd(action),
    }
}
