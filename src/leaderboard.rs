use crate::perf_log::{OpAggregate, ProfileSummary};
use crate::vulkan::DeviceReport;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fs;
use std::path::{Path, PathBuf};

pub const SCHEMA_VERSION: u32 = 1;
pub const MAX_EXPORT_SIGNATURES: usize = 50;

fn is_software_gpu(gpu: &DeviceReport) -> bool {
    let lower_name = gpu.name.to_ascii_lowercase();
    gpu.device_type == "CPU / Software"
        || lower_name.contains("llvmpipe")
        || lower_name.contains("swiftshader")
}

pub fn select_export_gpu(
    devices: &[DeviceReport],
    requested: Option<usize>,
    visible_env: Option<&str>,
) -> Result<Option<DeviceReport>, String> {
    if let Some(idx) = requested {
        return devices
            .iter()
            .find(|d| d.index == idx)
            .cloned()
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "GPU index {idx} not found ({} Vulkan devices detected; run `vk-evolve doctor` to list indices)",
                    devices.len()
                )
            });
    }

    if let Some(env_val) = visible_env
        && let Some(first) = env_val
            .split(',')
            .map(str::trim)
            .find(|s| !s.is_empty())
        && let Ok(idx) = first.parse::<usize>()
        && let Some(dev) = devices.iter().find(|d| d.index == idx)
    {
        return Ok(Some(dev.clone()));
    }

    if let Some(discrete) = devices
        .iter()
        .find(|d| d.device_type == "Discrete GPU" && !is_software_gpu(d))
    {
        return Ok(Some(discrete.clone()));
    }

    if let Some(hw) = devices.iter().find(|d| !is_software_gpu(d)) {
        return Ok(Some(hw.clone()));
    }

    Ok(devices.first().cloned())
}

pub fn trim_profile_for_export(mut profile: ProfileSummary) -> ProfileSummary {
    profile.by_signature.truncate(MAX_EXPORT_SIGNATURES);
    profile
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaderboardEntry {
    pub schema_version: u32,
    pub os: String,
    pub arch: String,
    pub workload: String,
    pub gpu: Option<DeviceReport>,
    pub profile: ProfileSummary,
}

#[derive(Debug, Clone)]
pub struct LoadedEntry {
    pub file_name: String,
    pub entry: LeaderboardEntry,
}

pub fn load_and_validate_dir(dir: &Path) -> Result<Vec<LoadedEntry>, Vec<String>> {
    let read_dir = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) => return Err(vec![format!("failed to read {}: {e}", dir.display())]),
    };

    let mut json_paths: Vec<PathBuf> = Vec::new();
    for item in read_dir {
        let item = match item {
            Ok(i) => i,
            Err(e) => return Err(vec![format!("failed to list {}: {e}", dir.display())]),
        };
        let path = item.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("json") {
            json_paths.push(path);
        }
    }
    json_paths.sort();

    if json_paths.is_empty() {
        return Err(vec![format!(
            "no leaderboard JSON files found in {}",
            dir.display()
        )]);
    }

    let mut entries = Vec::with_capacity(json_paths.len());
    let mut errors = Vec::new();

    for path in json_paths {
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();

        if let Err(msg) = validate_file_name(&file_name) {
            errors.push(format!("{file_name}: {msg}"));
        }

        let raw = match fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) => {
                errors.push(format!("{file_name}: failed to read file: {e}"));
                continue;
            }
        };

        let entry: LeaderboardEntry = match serde_json::from_str(&raw) {
            Ok(parsed) => parsed,
            Err(e) => {
                errors.push(format!("{file_name}: invalid JSON schema: {e}"));
                continue;
            }
        };

        let entry_errors = validate_entry(&entry);
        if entry_errors.is_empty() {
            entries.push(LoadedEntry { file_name, entry });
        } else {
            for err in entry_errors {
                errors.push(format!("{file_name}: {err}"));
            }
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    Ok(entries)
}

fn validate_file_name(file_name: &str) -> Result<(), String> {
    let stem = file_name
        .strip_suffix(".json")
        .ok_or_else(|| "file must end with .json".to_string())?;
    if stem.is_empty() {
        return Err("file stem cannot be empty".to_string());
    }
    let valid = stem
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_');
    if !valid {
        return Err("file name must use lowercase ASCII letters, digits, '-' or '_'".to_string());
    }
    Ok(())
}

pub fn validate_entry(entry: &LeaderboardEntry) -> Vec<String> {
    let mut errors = Vec::new();

    if entry.schema_version != SCHEMA_VERSION {
        errors.push(format!(
            "unsupported schema_version {} (expected {})",
            entry.schema_version, SCHEMA_VERSION
        ));
    }

    if entry.os.trim().is_empty() {
        errors.push("os must not be empty".to_string());
    }
    if entry.arch.trim().is_empty() {
        errors.push("arch must not be empty".to_string());
    }
    if entry.workload.trim().is_empty() {
        errors.push("workload must not be empty".to_string());
    } else if has_table_control_chars(&entry.workload) {
        errors.push("workload must not contain newlines or '|' characters".to_string());
    }

    match &entry.gpu {
        None => errors.push("gpu metadata is required".to_string()),
        Some(gpu) => {
            if gpu.name.trim().is_empty() {
                errors.push("gpu.name must not be empty".to_string());
            } else if has_table_control_chars(&gpu.name) {
                errors.push("gpu.name must not contain newlines or '|' characters".to_string());
            }
            if gpu.vendor.trim().is_empty() {
                errors.push("gpu.vendor must not be empty".to_string());
            }
            if gpu.device_type.trim().is_empty() {
                errors.push("gpu.device_type must not be empty".to_string());
            }
            let lower_name = gpu.name.to_ascii_lowercase();
            if gpu.device_type == "CPU / Software"
                || lower_name.contains("llvmpipe")
                || lower_name.contains("swiftshader")
            {
                errors.push(format!(
                    "software Vulkan renderer is not eligible for the GPU leaderboard ({})",
                    gpu.name
                ));
            }
            if gpu.api_version.trim().is_empty() {
                errors.push("gpu.api_version must not be empty".to_string());
            }
            if gpu.driver_name.trim().is_empty() {
                errors.push("gpu.driver_name must not be empty".to_string());
            }
            if gpu.subgroup_size == 0 {
                errors.push("gpu.subgroup_size must be > 0".to_string());
            }
        }
    }

    if entry.profile.blocks == 0 {
        errors.push("profile.blocks must be > 0".to_string());
    }
    if !entry.profile.total_gpu_ms.is_finite() || entry.profile.total_gpu_ms <= 0.0 {
        errors.push("profile.total_gpu_ms must be finite and > 0".to_string());
    }
    if entry.profile.by_family.is_empty() {
        errors.push("profile.by_family must not be empty".to_string());
    } else {
        for (idx, op) in entry.profile.by_family.iter().enumerate() {
            validate_op_aggregate(op, &format!("profile.by_family[{idx}]"), &mut errors);
        }

        let share_sum: f64 = entry.profile.by_family.iter().map(|o| o.share_pct).sum();
        if !share_sum.is_finite() || !(95.0..=105.0).contains(&share_sum) {
            errors.push(format!(
                "profile.by_family share_pct sums to {share_sum:.2}%, expected ~100%"
            ));
        }

        if entry.profile.total_gpu_ms.is_finite() && entry.profile.total_gpu_ms > 0.0 {
            let fam_ms: f64 = entry
                .profile
                .by_family
                .iter()
                .map(|o| o.total_us / 1000.0)
                .sum();
            let diff = (fam_ms - entry.profile.total_gpu_ms).abs();
            let tol = (entry.profile.total_gpu_ms * 0.05).max(1.0);
            if diff > tol {
                errors.push(format!(
                    "profile.by_family total ({fam_ms:.2} ms) does not match profile.total_gpu_ms ({:.2} ms)",
                    entry.profile.total_gpu_ms
                ));
            }
        }
    }

    for (idx, op) in entry.profile.by_signature.iter().enumerate() {
        validate_op_aggregate(op, &format!("profile.by_signature[{idx}]"), &mut errors);
    }

    errors
}

fn validate_op_aggregate(op: &OpAggregate, path: &str, errors: &mut Vec<String>) {
    if op.name.trim().is_empty() {
        errors.push(format!("{path}.name must not be empty"));
    }
    if op.dispatches == 0 {
        errors.push(format!("{path}.dispatches must be > 0"));
    }
    if !op.total_us.is_finite() || op.total_us < 0.0 {
        errors.push(format!("{path}.total_us must be finite and >= 0"));
    }
    if !op.avg_us.is_finite() || op.avg_us < 0.0 {
        errors.push(format!("{path}.avg_us must be finite and >= 0"));
    }
    if !op.share_pct.is_finite() || !(0.0..=100.5).contains(&op.share_pct) {
        errors.push(format!(
            "{path}.share_pct must be finite and in 0..=100.5"
        ));
    }
    if let Some(g) = op.max_gflops
        && (!g.is_finite() || g < 0.0)
    {
        errors.push(format!("{path}.max_gflops must be finite and >= 0"));
    }
}

fn has_table_control_chars(s: &str) -> bool {
    s.contains('\n') || s.contains('\r') || s.contains('|')
}

fn format_os(os: &str) -> String {
    match os.to_ascii_lowercase().as_str() {
        "linux" => "Linux".to_string(),
        "windows" => "Windows".to_string(),
        "macos" => "macOS".to_string(),
        other => other.to_string(),
    }
}

fn format_driver_os(gpu: &DeviceReport, os: &str) -> String {
    let driver = if !gpu.driver_info.trim().is_empty() {
        gpu.driver_info.trim()
    } else {
        gpu.driver_name.trim()
    };
    format!("{} / {}", sanitize_cell(driver), format_os(os))
}

fn format_rebar(gpu: &DeviceReport) -> &'static str {
    if gpu.uma {
        "UMA"
    } else if gpu.rebar {
        "Yes"
    } else {
        "No"
    }
}

fn format_top_bottlenecks(by_family: &[OpAggregate]) -> String {
    let mut sorted: Vec<&OpAggregate> = by_family.iter().collect();
    sorted.sort_by(|a, b| {
        b.total_us
            .partial_cmp(&a.total_us)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.name.cmp(&b.name))
    });

    sorted
        .into_iter()
        .take(2)
        .map(|op| format!("`{}` ({:.1}%)", sanitize_cell(&op.name), op.share_pct))
        .collect::<Vec<_>>()
        .join(", ")
}

fn sanitize_cell(s: &str) -> String {
    s.trim().replace('|', "/").replace(['\r', '\n'], " ")
}

pub fn render_readme(entries: &[LoadedEntry]) -> String {
    let mut rows: Vec<&LoadedEntry> = entries.iter().collect();
    rows.sort_by(|a, b| {
        a.entry
            .workload
            .cmp(&b.entry.workload)
            .then_with(|| {
                a.entry
                    .profile
                    .total_gpu_ms
                    .partial_cmp(&b.entry.profile.total_gpu_ms)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.file_name.cmp(&b.file_name))
    });

    let mut out = String::new();
    out.push_str("# Community GPU leaderboard (`ggml-vulkan`)\n\n");
    out.push_str("`GGML_VK_PERF_LOGGER=1` bottleneck profiles from consumer AMD, Intel, and handheld GPUs. Each entry is a single JSON file written by `vk-evolve profile --export`.\n\n");
    out.push_str("## Current entries\n\n");
    out.push_str("| GPU | Driver / OS | ReBAR | CoopMat | Workload | Total GPU ms | Top bottleneck | File |\n");
    out.push_str("| --- | --- | :---: | :---: | --- | ---: | --- | --- |\n");

    for item in rows {
        let Some(gpu) = &item.entry.gpu else {
            continue;
        };
        let gpu_col = sanitize_cell(&gpu.name);
        let driver_col = format_driver_os(gpu, &item.entry.os);
        let rebar_col = format_rebar(gpu);
        let coopmat_col = if gpu.coopmat { "Yes" } else { "No" };
        let workload_col = format!("`{}`", sanitize_cell(&item.entry.workload));
        let total_ms_col = format!("{:.2}", item.entry.profile.total_gpu_ms);
        let bottleneck_col = format_top_bottlenecks(&item.entry.profile.by_family);
        let file_col = format!("[{}]({})", item.file_name, item.file_name);

        out.push_str(&format!(
            "| {gpu_col} | {driver_col} | {rebar_col} | {coopmat_col} | {workload_col} | {total_ms_col} | {bottleneck_col} | {file_col} |\n"
        ));
    }

    out.push_str("\n## Add your GPU\n\n");
    out.push_str("Results from AMD RX 6000, RX 7000, and RX 9000 GPUs, Steam Deck, ROG Ally, AMD Strix Halo, and Intel Arc (A770, B580, Core Ultra iGPU) are welcome.\n\n");
    out.push_str("1. Download a prebuilt Linux or Windows binary from [GitHub Releases](https://github.com/AccursedGalaxy/vk-evolve/releases), or build from source with `cargo build --release --locked`.\n");
    out.push_str("2. Check your Vulkan device index and driver with `vk-evolve doctor`.\n");
    out.push_str("3. Run `vk-evolve profile --export` on a `whisper.cpp` or `llama.cpp` command. On multi-GPU or iGPU+dGPU systems, pass `--gpu <index>` from `vk-evolve doctor` (or set `GGML_VK_VISIBLE_DEVICES`). File names must use lowercase ASCII letters, digits, `-`, or `_` and end in `.json`. Software renderers (`llvmpipe`, `swiftshader`) are rejected.\n");
    out.push_str("4. Regenerate the table, validate locally, and open a PR with your JSON file and the updated `results/leaderboard/README.md`.\n\n");
    out.push_str("```bash\n");
    out.push_str("# 1. Check your Vulkan setup and GPU index\n");
    out.push_str("vk-evolve doctor\n\n");
    out.push_str("# 2a. Profile whisper.cpp and export JSON\n");
    out.push_str("vk-evolve profile \\\n");
    out.push_str("  --workload whisper-large-v3-turbo-q5_0 \\\n");
    out.push_str("  --export results/leaderboard/<vendor>-<gpu>-<driver>.json \\\n");
    out.push_str("  -- whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin -f samples/jfk.wav -t 8\n\n");
    out.push_str("# 2b. Or profile llama.cpp (pass --gpu <index> if you have multiple GPUs)\n");
    out.push_str("vk-evolve profile \\\n");
    out.push_str("  --workload llama-qwen2.5-3b-q4_k_m \\\n");
    out.push_str("  --export results/leaderboard/<vendor>-<gpu>-<driver>-llama.json \\\n");
    out.push_str("  -- llama-bench -m models/qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512 -n 128 -r 1\n\n");
    out.push_str("# 3. Regenerate the table and validate before opening a PR\n");
    out.push_str("vk-evolve leaderboard render\n");
    out.push_str("vk-evolve leaderboard validate --check-readme\n");
    out.push_str("```\n");

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_entry() -> LeaderboardEntry {
        LeaderboardEntry {
            schema_version: 1,
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            workload: "whisper-large-v3-turbo-q5_0".to_string(),
            gpu: Some(DeviceReport {
                index: 0,
                name: "AMD Radeon RX 6800 XT (RADV NAVI21)".to_string(),
                vendor: "AMD".to_string(),
                vendor_id: 0x1002,
                device_id: 0x73BF,
                device_type: "Discrete GPU".to_string(),
                api_version: "1.4.354".to_string(),
                driver_name: "radv".to_string(),
                driver_info: "Mesa 26.2.5-arch1.1".to_string(),
                vram_mib: 16368,
                host_visible_vram_mib: 16368,
                uma: false,
                rebar: true,
                bar1_trap: false,
                subgroup_size: 64,
                min_subgroup_size: 32,
                max_subgroup_size: 64,
                shared_memory_bytes: 65536,
                fp16: true,
                int_dot: true,
                coopmat: false,
                warnings: Vec::new(),
                tips: Vec::new(),
            }),
            profile: ProfileSummary {
                blocks: 10,
                total_gpu_ms: 100.0,
                by_family: vec![
                    OpAggregate {
                        name: "MUL_MAT".to_string(),
                        dispatches: 20,
                        total_us: 70_000.0,
                        avg_us: 3500.0,
                        share_pct: 70.0,
                        max_gflops: Some(25000.0),
                    },
                    OpAggregate {
                        name: "FLASH_ATTN_EXT".to_string(),
                        dispatches: 10,
                        total_us: 30_000.0,
                        avg_us: 3000.0,
                        share_pct: 30.0,
                        max_gflops: Some(14000.0),
                    },
                ],
                by_signature: Vec::new(),
                hints: Vec::new(),
            },
        }
    }

    #[test]
    fn accepts_valid_entry() {
        let errs = validate_entry(&sample_entry());
        assert!(errs.is_empty(), "unexpected errors: {errs:?}");
    }

    #[test]
    fn rejects_invalid_schema_and_software_gpu() {
        let mut entry = sample_entry();
        entry.schema_version = 99;
        entry.gpu.as_mut().unwrap().name = "llvmpipe (LLVM 19.1.0)".to_string();
        entry.gpu.as_mut().unwrap().device_type = "CPU / Software".to_string();
        let errs = validate_entry(&entry);
        assert!(errs.iter().any(|e| e.contains("schema_version")));
        assert!(errs.iter().any(|e| e.contains("software Vulkan renderer")));
    }

    #[test]
    fn rejects_inconsistent_profile_totals() {
        let mut entry = sample_entry();
        entry.profile.total_gpu_ms = 500.0;
        let errs = validate_entry(&entry);
        assert!(errs.iter().any(|e| e.contains("does not match")));
    }

    #[test]
    fn validates_file_names() {
        assert!(validate_file_name("amd-rx-6800-xt-radv.json").is_ok());
        assert!(validate_file_name("intel_arc_b580.json").is_ok());
        assert!(validate_file_name("Bad Name.json").is_err());
        assert!(validate_file_name(".json").is_err());
    }

    #[test]
    fn renders_sorted_markdown_table() {
        let slow = LoadedEntry {
            file_name: "slow-gpu.json".to_string(),
            entry: sample_entry(),
        };
        let mut fast_entry = sample_entry();
        fast_entry.gpu.as_mut().unwrap().name = "AMD Radeon RX 7900 XTX".to_string();
        fast_entry.gpu.as_mut().unwrap().coopmat = true;
        fast_entry.profile.total_gpu_ms = 50.0;
        fast_entry.profile.by_family[0].total_us = 35_000.0;
        fast_entry.profile.by_family[1].total_us = 15_000.0;
        let fast = LoadedEntry {
            file_name: "fast-gpu.json".to_string(),
            entry: fast_entry,
        };

        let md = render_readme(&[slow, fast]);
        let fast_pos = md.find("fast-gpu.json").expect("fast row");
        let slow_pos = md.find("slow-gpu.json").expect("slow row");
        assert!(fast_pos < slow_pos);
        assert!(md.contains("| AMD Radeon RX 7900 XTX | Mesa 26.2.5-arch1.1 / Linux | Yes | Yes | `whisper-large-v3-turbo-q5_0` | 50.00 | `MUL_MAT` (70.0%), `FLASH_ATTN_EXT` (30.0%) | [fast-gpu.json](fast-gpu.json) |"));
    }

    #[test]
    fn validates_checked_in_leaderboard_entries() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("results/leaderboard");
        let entries = load_and_validate_dir(&dir).expect("checked-in leaderboard should be valid");
        assert!(!entries.is_empty());
    }

    #[test]
    fn selects_export_gpu_with_precedence() {
        let mut sw = sample_entry().gpu.unwrap();
        sw.index = 0;
        sw.name = "llvmpipe".to_string();
        sw.device_type = "CPU / Software".to_string();

        let mut igpu = sample_entry().gpu.unwrap();
        igpu.index = 1;
        igpu.name = "AMD Radeon Graphics".to_string();
        igpu.device_type = "Integrated GPU".to_string();

        let mut dgpu = sample_entry().gpu.unwrap();
        dgpu.index = 2;
        dgpu.name = "AMD Radeon RX 6800 XT".to_string();
        dgpu.device_type = "Discrete GPU".to_string();

        let devices = vec![sw, igpu, dgpu];

        // Default prefers discrete hardware GPU over software/iGPU.
        let picked = select_export_gpu(&devices, None, None).unwrap().unwrap();
        assert_eq!(picked.index, 2);

        // GGML_VK_VISIBLE_DEVICES overrides default auto-pick.
        let picked = select_export_gpu(&devices, None, Some("1,2")).unwrap().unwrap();
        assert_eq!(picked.index, 1);

        // Explicit --gpu overrides env var.
        let picked = select_export_gpu(&devices, Some(0), Some("1")).unwrap().unwrap();
        assert_eq!(picked.index, 0);

        // Out-of-range --gpu fails clearly.
        assert!(select_export_gpu(&devices, Some(9), None).is_err());
    }

    #[test]
    fn trims_exported_signatures() {
        let mut profile = sample_entry().profile;
        for i in 0..80 {
            profile.by_signature.push(OpAggregate {
                name: format!("OP_{i}"),
                dispatches: 1,
                total_us: 10.0,
                avg_us: 10.0,
                share_pct: 0.1,
                max_gflops: None,
            });
        }
        let trimmed = trim_profile_for_export(profile);
        assert_eq!(trimmed.by_signature.len(), MAX_EXPORT_SIGNATURES);
    }
}
