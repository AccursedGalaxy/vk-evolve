use crate::perf_log::{OpAggregate, ProfileSummary};
use crate::vulkan::DeviceReport;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::fs;
use std::path::{Path, PathBuf};

pub const SCHEMA_VERSION: u32 = 1;
pub const BENCH_SCHEMA_VERSION: u32 = 2;
pub const MAX_EXPORT_SIGNATURES: usize = 50;
pub const STANDARD_BENCH_WORKLOAD: &str = "llama-qwen2.5-3b-q4_k_m";
pub const STANDARD_MODEL_N_PARAMS: u64 = 3_397_103_616;
pub const STANDARD_MODEL_SIZE_BYTES: u64 = 2_098_976_768;
pub const STANDARD_MIN_SAMPLES: usize = 3;
const REQUIRED_STANDARD_TESTS: [(u32, u32, u32, &str); 4] = [
    (512, 0, 0, "pp512"),
    (2048, 0, 0, "pp2048"),
    (0, 128, 0, "tg128"),
    (0, 128, 4096, "tg128@d4096"),
];

fn is_software_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("llvmpipe") || lower.contains("swiftshader")
}

fn is_software_gpu(gpu: &DeviceReport) -> bool {
    gpu.device_type == "CPU / Software" || is_software_name(&gpu.name)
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

pub fn slugify_filename(gpu_name: &str, driver: Option<&str>, suffix: &str) -> String {
    let mut raw = gpu_name.to_string();
    if let Some(drv) = driver {
        let trimmed = drv.trim();
        if !trimmed.is_empty() && !raw.to_ascii_lowercase().contains(&trimmed.to_ascii_lowercase())
        {
            raw.push('-');
            raw.push_str(trimmed);
        }
    }
    if !suffix.is_empty() {
        raw.push('-');
        raw.push_str(suffix);
    }

    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let slug = slug.trim_matches('-');
    let stem = if slug.is_empty() { "gpu-bench" } else { slug };
    format!("{stem}.json")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchTestResult {
    pub test: String,
    pub n_prompt: u32,
    pub n_gen: u32,
    pub n_depth: u32,
    pub avg_ts: f64,
    pub stddev_ts: f64,
    pub samples: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaBenchSummary {
    // Compare launch settings locally. They can include private model paths.
    #[serde(skip)]
    pub extra_settings: serde_json::Map<String, serde_json::Value>,
    pub source: String,
    pub build_commit: String,
    pub build_number: u64,
    pub backends: String,
    pub model_type: String,
    pub model_size_bytes: u64,
    pub model_n_params: u64,
    pub flash_attn: bool,
    pub type_k: String,
    pub type_v: String,
    pub n_batch: u32,
    pub n_ubatch: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_info: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_info: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_profile: Option<String>,
    pub tests: Vec<BenchTestResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaderboardEntry {
    pub schema_version: u32,
    pub os: String,
    pub arch: String,
    pub workload: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<DeviceReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware_note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bench: Option<LlamaBenchSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<ProfileSummary>,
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

    if entry.schema_version != SCHEMA_VERSION && entry.schema_version != BENCH_SCHEMA_VERSION {
        errors.push(format!(
            "unsupported schema_version {} (expected {} or {})",
            entry.schema_version, SCHEMA_VERSION, BENCH_SCHEMA_VERSION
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

    if let Some(gpu) = &entry.gpu {
        validate_device_report(gpu, &mut errors);
    } else if entry.schema_version == SCHEMA_VERSION {
        errors.push("gpu metadata is required".to_string());
    } else {
        match &entry.gpu_name {
            Some(name) if !name.trim().is_empty() => {
                if has_table_control_chars(name) {
                    errors.push("gpu_name must not contain newlines or '|' characters".to_string());
                }
                if is_software_name(name) {
                    errors.push(format!(
                        "software Vulkan renderer is not eligible for the GPU leaderboard ({name})"
                    ));
                }
            }
            _ => errors.push("either gpu metadata or gpu_name is required".to_string()),
        }
        match &entry.driver {
            Some(drv) if !drv.trim().is_empty() => {
                if has_table_control_chars(drv) {
                    errors.push("driver must not contain newlines or '|' characters".to_string());
                }
            }
            _ => errors.push("driver is required when gpu metadata is omitted".to_string()),
        }
    }

    if let Some(note) = &entry.hardware_note {
        if entry.bench.is_none() || entry.gpu.is_some() {
            errors.push("hardware_note requires an imported benchmark without GPU diagnostics".to_string());
        }
        if note.trim().is_empty() || has_table_control_chars(note) {
            errors.push("hardware_note must be one nonempty line without '|' characters".to_string());
        }
    }

    if entry.schema_version == BENCH_SCHEMA_VERSION {
        match &entry.bench {
            None => errors.push("bench summary is required for schema_version 2".to_string()),
            Some(bench) => validate_bench_summary(&entry.workload, bench, &mut errors),
        }
    } else if let Some(bench) = &entry.bench {
        validate_bench_summary(&entry.workload, bench, &mut errors);
    }

    if let Some(profile) = &entry.profile {
        validate_profile_summary(profile, &mut errors);
    } else if entry.schema_version == SCHEMA_VERSION {
        errors.push("profile is required for schema_version 1".to_string());
    }

    errors
}

fn validate_device_report(gpu: &DeviceReport, errors: &mut Vec<String>) {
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
    if is_software_gpu(gpu) {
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

pub(crate) fn validate_run(bench: &LlamaBenchSummary, errors: &mut Vec<String>) {
    if bench.build_commit.trim().is_empty() {
        errors.push("bench.build_commit must not be empty".to_string());
    } else if has_table_control_chars(&bench.build_commit) {
        errors.push("bench.build_commit must not contain newlines or '|' characters".to_string());
    }
    if !bench.backends.to_ascii_lowercase().contains("vulkan") {
        errors.push(format!(
            "bench.backends must include Vulkan (got '{}')",
            bench.backends
        ));
    }
    if bench.model_type.trim().is_empty() {
        errors.push("bench.model_type must not be empty".to_string());
    }
    if bench.tests.is_empty() {
        errors.push("bench.tests must not be empty".to_string());
    }
    let mut seen = std::collections::HashSet::new();
    for (idx, t) in bench.tests.iter().enumerate() {
        let label = crate::bench::format_test_label(t.n_prompt, t.n_gen, t.n_depth);
        if t.test != label {
            errors.push(format!("bench.tests[{idx}].test must be '{label}'"));
        }
        if !seen.insert((t.n_prompt, t.n_gen, t.n_depth)) {
            errors.push(format!("Duplicate benchmark test '{label}'"));
        }
        if t.n_prompt == 0 && t.n_gen == 0 {
            errors.push(format!(
                "bench.tests[{idx}] must have n_prompt > 0 or n_gen > 0"
            ));
        }
        if !t.avg_ts.is_finite() || t.avg_ts <= 0.0 {
            errors.push(format!(
                "bench.tests[{idx}].avg_ts must be finite and > 0"
            ));
        }
        if !t.stddev_ts.is_finite() || t.stddev_ts < 0.0 {
            errors.push(format!(
                "bench.tests[{idx}].stddev_ts must be finite and >= 0"
            ));
        }
        if t.samples == 0 {
            errors.push(format!("bench.tests[{idx}].samples must be > 0"));
        }
    }
}

fn validate_bench_summary(workload: &str, bench: &LlamaBenchSummary, errors: &mut Vec<String>) {
    validate_run(bench, errors);
    if workload == STANDARD_BENCH_WORKLOAD {
        let model_lower = bench.model_type.to_ascii_lowercase();
        if bench.model_n_params != STANDARD_MODEL_N_PARAMS
            || bench.model_size_bytes != STANDARD_MODEL_SIZE_BYTES
            || !model_lower.contains("qwen2")
            || !model_lower.contains("q4_k")
            || !model_lower.contains("medium")
        {
            errors.push(format!(
                "standard workload '{STANDARD_BENCH_WORKLOAD}' requires Qwen2.5-3B-Instruct Q4_K_M (n_params={STANDARD_MODEL_N_PARAMS}, size={STANDARD_MODEL_SIZE_BYTES}); got '{}' (n_params={}, size={})",
                bench.model_type, bench.model_n_params, bench.model_size_bytes
            ));
        }
        if !bench.flash_attn {
            errors.push(format!(
                "standard workload '{STANDARD_BENCH_WORKLOAD}' requires flash_attn=true (-fa 1)"
            ));
        }
        if !bench.type_k.eq_ignore_ascii_case("f16") || !bench.type_v.eq_ignore_ascii_case("f16") {
            errors.push(format!(
                "standard workload '{STANDARD_BENCH_WORKLOAD}' requires f16 KV cache (got {}/{})",
                bench.type_k, bench.type_v
            ));
        }
        for (n_prompt, n_gen, n_depth, label) in REQUIRED_STANDARD_TESTS {
            match find_test(bench, n_prompt, n_gen, n_depth) {
                None => errors.push(format!(
                    "standard workload '{STANDARD_BENCH_WORKLOAD}' is missing required test '{label}'"
                )),
                Some(t) if t.samples < STANDARD_MIN_SAMPLES => errors.push(format!(
                    "standard workload '{STANDARD_BENCH_WORKLOAD}' test '{label}' has {} sample(s), expected >= {STANDARD_MIN_SAMPLES} (-r 3)",
                    t.samples
                )),
                Some(_) => {}
            }
        }
    }
}

fn validate_profile_summary(profile: &ProfileSummary, errors: &mut Vec<String>) {
    if profile.blocks == 0 {
        errors.push("profile.blocks must be > 0".to_string());
    }
    if !profile.total_gpu_ms.is_finite() || profile.total_gpu_ms <= 0.0 {
        errors.push("profile.total_gpu_ms must be finite and > 0".to_string());
    }
    if profile.by_family.is_empty() {
        errors.push("profile.by_family must not be empty".to_string());
    } else {
        for (idx, op) in profile.by_family.iter().enumerate() {
            validate_op_aggregate(op, &format!("profile.by_family[{idx}]"), errors);
        }

        let share_sum: f64 = profile.by_family.iter().map(|o| o.share_pct).sum();
        if !share_sum.is_finite() || !(95.0..=105.0).contains(&share_sum) {
            errors.push(format!(
                "profile.by_family share_pct sums to {share_sum:.2}%, expected ~100%"
            ));
        }

        if profile.total_gpu_ms.is_finite() && profile.total_gpu_ms > 0.0 {
            let fam_ms: f64 = profile.by_family.iter().map(|o| o.total_us / 1000.0).sum();
            let diff = (fam_ms - profile.total_gpu_ms).abs();
            let tol = (profile.total_gpu_ms * 0.05).max(1.0);
            if diff > tol {
                errors.push(format!(
                    "profile.by_family total ({fam_ms:.2} ms) does not match profile.total_gpu_ms ({:.2} ms)",
                    profile.total_gpu_ms
                ));
            }
        }
    }

    for (idx, op) in profile.by_signature.iter().enumerate() {
        validate_op_aggregate(op, &format!("profile.by_signature[{idx}]"), errors);
    }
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

fn entry_gpu_name(entry: &LeaderboardEntry) -> String {
    if let Some(gpu) = &entry.gpu {
        sanitize_cell(&gpu.name)
    } else if let Some(name) = &entry.gpu_name {
        sanitize_cell(name)
    } else {
        "Unknown GPU".to_string()
    }
}

fn entry_driver_os(entry: &LeaderboardEntry) -> String {
    let driver = if let Some(gpu) = &entry.gpu {
        if !gpu.driver_info.trim().is_empty() {
            gpu.driver_info.trim()
        } else {
            gpu.driver_name.trim()
        }
    } else if let Some(drv) = &entry.driver {
        drv.trim()
    } else {
        "unknown"
    };
    format!("{} / {}", sanitize_cell(driver), format_os(&entry.os))
}

fn format_rebar(gpu: Option<&DeviceReport>) -> &'static str {
    match gpu {
        Some(g) if g.uma => "UMA",
        Some(g) if g.rebar => "Yes",
        Some(_) => "No",
        None => "-",
    }
}

fn format_coopmat(gpu: Option<&DeviceReport>) -> &'static str {
    match gpu {
        Some(g) if g.coopmat => "Yes",
        Some(_) => "No",
        None => "-",
    }
}

fn find_test(
    bench: &LlamaBenchSummary,
    n_prompt: u32,
    n_gen: u32,
    n_depth: u32,
) -> Option<&BenchTestResult> {
    bench
        .tests
        .iter()
        .find(|t| t.n_prompt == n_prompt && t.n_gen == n_gen && t.n_depth == n_depth)
}

fn find_bench_metric(bench: &LlamaBenchSummary, n_prompt: u32, n_gen: u32, n_depth: u32) -> Option<f64> {
    find_test(bench, n_prompt, n_gen, n_depth).map(|t| t.avg_ts)
}

fn context_change(bench: &LlamaBenchSummary, prompt: u32, generation: u32) -> String {
    let (Some(empty), Some(deep)) = (
        find_test(bench, prompt, generation, 0),
        find_test(bench, prompt, generation, 4096),
    ) else {
        return "-".into();
    };
    if empty.samples < STANDARD_MIN_SAMPLES || empty.samples != deep.samples {
        return "-".into();
    }
    let change = (deep.avg_ts / empty.avg_ts - 1.0) * 100.0;
    if !change.is_finite() {
        return "-".into();
    }
    format!("{:.2} ({change:+.1}%, n={})", deep.avg_ts, deep.samples)
}

fn format_ts(val: Option<f64>) -> String {
    match val {
        Some(v) => format!("{v:.2}"),
        None => "-".to_string(),
    }
}

fn format_top_bottlenecks(by_family: &[OpAggregate], limit: usize) -> String {
    let mut sorted: Vec<&OpAggregate> = by_family.iter().collect();
    sorted.sort_by(|a, b| {
        b.total_us
            .partial_cmp(&a.total_us)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.name.cmp(&b.name))
    });

    sorted
        .into_iter()
        .take(limit)
        .map(|op| format!("`{}` ({:.1}%)", sanitize_cell(&op.name), op.share_pct))
        .collect::<Vec<_>>()
        .join(", ")
}

fn sanitize_cell(s: &str) -> String {
    s.trim().replace('|', "/").replace(['\r', '\n'], " ")
}

fn render_context_comparison(out: &mut String, rows: &[&LoadedEntry]) {
    out.push_str("## Throughput with 4,096 tokens in context\n\n");
    out.push_str("Throughput is in tokens per second. Each percentage shows the change from an empty context on the same system. The sample count `n` is the same at both depths. A dash means a measurement is missing, the counts differ, or either count is below three.\n\n");
    out.push_str("| GPU | 512 prompt tokens | 2,048 prompt tokens | 128 generated tokens | Largest share of profiled GPU time |\n");
    out.push_str("| --- | ---: | ---: | ---: | --- |\n");
    for item in rows {
        let bench = item.entry.bench.as_ref().unwrap();
        let gpu = entry_gpu_name(&item.entry);
        let pp512 = context_change(bench, 512, 0);
        let pp2048 = context_change(bench, 2048, 0);
        let tg128 = context_change(bench, 0, 128);
        let top = item.entry.profile.as_ref().map_or_else(
            || "No profile".to_string(),
            |profile| format_top_bottlenecks(&profile.by_family, 1),
        );
        out.push_str(&format!(
            "| [{gpu}]({}) | {pp512} | {pp2048} | {tg128} | {top} |\n",
            item.file_name
        ));
    }
    out.push_str("\nBuilds, drivers and clock settings can differ across systems. Small changes may reflect run-to-run variation. The operation shares come from separate profiling runs and cannot explain the change at 4,096 tokens on their own.\n\n");
}

pub fn render_readme(entries: &[LoadedEntry]) -> String {
    let mut bench_rows: Vec<&LoadedEntry> = entries
        .iter()
        .filter(|item| item.entry.bench.is_some() && item.entry.workload == STANDARD_BENCH_WORKLOAD)
        .collect();
    bench_rows.sort_by(|a, b| {
        let ba = a.entry.bench.as_ref().unwrap();
        let bb = b.entry.bench.as_ref().unwrap();
        let ta = find_bench_metric(ba, 0, 128, 0).unwrap_or(0.0);
        let tb = find_bench_metric(bb, 0, 128, 0).unwrap_or(0.0);
        tb.partial_cmp(&ta)
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                let pa = find_bench_metric(ba, 512, 0, 0).unwrap_or(0.0);
                let pb = find_bench_metric(bb, 512, 0, 0).unwrap_or(0.0);
                pb.partial_cmp(&pa).unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.file_name.cmp(&b.file_name))
    });

    let mut profile_rows: Vec<&LoadedEntry> = entries
        .iter()
        .filter(|item| item.entry.profile.is_some())
        .collect();
    profile_rows.sort_by(|a, b| {
        let pa = a.entry.profile.as_ref().unwrap();
        let pb = b.entry.profile.as_ref().unwrap();
        a.entry
            .workload
            .cmp(&b.entry.workload)
            .then_with(|| {
                pa.total_gpu_ms
                    .partial_cmp(&pb.total_gpu_ms)
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.file_name.cmp(&b.file_name))
    });

    let mut out = String::new();
    out.push_str("# Community GPU leaderboard (`ggml-vulkan`)\n\n");
    out.push_str("Standard `llama.cpp` Vulkan throughput numbers and `GGML_VK_PERF_LOGGER=1` bottleneck profiles from consumer AMD, Intel, and handheld GPUs. Contributions work with either stock `llama-bench` (no `vk-evolve` binary needed) or `vk-evolve bench`.\n\n");

    out.push_str("## `llama.cpp` Vulkan benchmark (`Qwen2.5-3B-Instruct-Q4_K_M`, `-fa 1`)\n\n");
    if bench_rows.is_empty() {
        out.push_str("_No benchmark entries yet._\n\n");
    } else {
        out.push_str("| GPU | Driver / OS | ReBAR | CoopMat | `pp512` (t/s) | `pp2048` (t/s) | `tg128` (t/s) | `tg128 @ d=4096` | Build | File |\n");
        out.push_str("| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | --- | --- |\n");
        for item in &bench_rows {
            let bench = item.entry.bench.as_ref().unwrap();
            let gpu_col = entry_gpu_name(&item.entry);
            let driver_col = entry_driver_os(&item.entry);
            let rebar_col = format_rebar(item.entry.gpu.as_ref());
            let coopmat_col = format_coopmat(item.entry.gpu.as_ref());
            let pp512 = format_ts(find_bench_metric(bench, 512, 0, 0));
            let pp2048 = format_ts(find_bench_metric(bench, 2048, 0, 0));
            let tg128 = format_ts(find_bench_metric(bench, 0, 128, 0));
            let tg128_4k = format_ts(find_bench_metric(bench, 0, 128, 4096));
            let build_col = format!("`{}`", sanitize_cell(&bench.build_commit));
            let file_col = format!("[{}]({})", item.file_name, item.file_name);

            out.push_str(&format!(
                "| {gpu_col} | {driver_col} | {rebar_col} | {coopmat_col} | {pp512} | {pp2048} | {tg128} | {tg128_4k} | {build_col} | {file_col} |\n"
            ));
        }
        out.push('\n');
        for item in &bench_rows {
            if let Some(note) = &item.entry.hardware_note {
                out.push_str(&format!("**{}** {}\n\n", entry_gpu_name(&item.entry), sanitize_cell(note)));
            }
        }
        render_context_comparison(&mut out, &bench_rows);
    }

    out.push_str("## Bottleneck profiles (`GGML_VK_PERF_LOGGER=1`)\n\n");
    if profile_rows.is_empty() {
        out.push_str("_No bottleneck profiles yet._\n\n");
    } else {
        out.push_str("| GPU | Driver / OS | ReBAR | CoopMat | Workload | Total GPU ms | Top bottleneck | File |\n");
        out.push_str("| --- | --- | :---: | :---: | --- | ---: | --- | --- |\n");
        for item in profile_rows {
            let profile = item.entry.profile.as_ref().unwrap();
            let gpu_col = entry_gpu_name(&item.entry);
            let driver_col = entry_driver_os(&item.entry);
            let rebar_col = format_rebar(item.entry.gpu.as_ref());
            let coopmat_col = format_coopmat(item.entry.gpu.as_ref());
            let workload_col = format!("`{}`", sanitize_cell(&item.entry.workload));
            let total_ms_col = format!("{:.2}", profile.total_gpu_ms);
            let bottleneck_col = format_top_bottlenecks(&profile.by_family, 2);
            let file_col = format!("[{}]({})", item.file_name, item.file_name);

            out.push_str(&format!(
                "| {gpu_col} | {driver_col} | {rebar_col} | {coopmat_col} | {workload_col} | {total_ms_col} | {bottleneck_col} | {file_col} |\n"
            ));
        }
        out.push('\n');
    }

    out.push_str("## Add your GPU\n\n");
    out.push_str("Results from AMD RX 6000, RX 7000, and RX 9000 GPUs, Steam Deck, ROG Ally, AMD Strix Halo, and Intel Arc (A770, B580, Core Ultra iGPU) are welcome.\n\n");

    out.push_str("### Option 1: Stock `llama.cpp` (no `vk-evolve` binary needed)\n\n");
    out.push_str("1. Download a Vulkan build from [`ggml-org/llama.cpp` Releases](https://github.com/ggml-org/llama.cpp/releases) and [`qwen2.5-3b-instruct-q4_k_m.gguf`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf) (1.96 GiB).\n");
    out.push_str("2. Run the standard benchmark and save the JSON output:\n\n");
    out.push_str("```bash\n");
    out.push_str("llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 3 --delay 1 -o json > bench.json\n");
    out.push_str("```\n\n");
    out.push_str("3. Optionally capture a quick per-op breakdown:\n\n");
    out.push_str("```bash\n");
    out.push_str("GGML_VK_PERF_LOGGER=1 llama-bench -m qwen2.5-3b-instruct-q4_k_m.gguf -fa 1 -p 512 -n 32 -r 1 > perf.log 2>&1\n");
    out.push_str("```\n\n");
    out.push_str("4. Paste `bench.json` (and optional `perf.log`) into the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml). Maintainers import it with `vk-evolve bench --from-json`.\n\n");

    out.push_str("### Option 2: One-command `vk-evolve bench`\n\n");
    out.push_str("Download a prebuilt Linux or Windows binary from [GitHub Releases](https://github.com/AccursedGalaxy/vk-evolve/releases) (or build with `cargo build --release --locked`), then run:\n\n");
    out.push_str("```bash\n");
    out.push_str("# Downloads and caches pinned official llama.cpp + Qwen2.5-3B-Instruct-Q4_K_M, runs the suite,\n");
    out.push_str("# collects Vulkan ReBAR/CoopMat/subgroup diagnostics + op profile, and writes a JSON file\n");
    out.push_str("vk-evolve bench\n\n");
    out.push_str("# Or point at your own llama-bench binary and model\n");
    out.push_str("vk-evolve bench --llama-bench ./llama-bench --model ./qwen2.5-3b-instruct-q4_k_m.gguf\n");
    out.push_str("```\n\n");
    out.push_str("Upload the generated JSON file via the [Benchmark Submission issue form](https://github.com/AccursedGalaxy/vk-evolve/issues/new?template=benchmark-submission.yml) or open a PR adding it under `results/leaderboard/` (run `vk-evolve leaderboard render` and `vk-evolve leaderboard validate --check-readme` if submitting a PR locally).\n\n");

    out.push_str("### Option 3: Profile any `whisper.cpp` or `llama.cpp` workload\n\n");
    out.push_str("```bash\n");
    out.push_str("vk-evolve doctor\n");
    out.push_str("vk-evolve profile \\\n");
    out.push_str("  --workload whisper-large-v3-turbo-q5_0 \\\n");
    out.push_str("  --export results/leaderboard/<vendor>-<gpu>-<driver>.json \\\n");
    out.push_str("  -- whisper-cli -m models/ggml-large-v3-turbo-q5_0.bin -f samples/jfk.wav -t 8\n");
    out.push_str("```\n");

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_v1_entry() -> LeaderboardEntry {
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
                bf16: Some(false),
                architecture: Some("AMD_RDNA2".to_string()),
                warnings: Vec::new(),
                tips: Vec::new(),
            }),
            gpu_name: None,
            driver: None,
            hardware_note: None,
            bench: None,
            profile: Some(ProfileSummary {
                skipped_blocks: None,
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
            }),
        }
    }

    fn sample_v2_import_entry() -> LeaderboardEntry {
        LeaderboardEntry {
            schema_version: 2,
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            workload: "llama-qwen2.5-3b-q4_k_m".to_string(),
            gpu: None,
            gpu_name: Some("AMD Radeon RX 7900 XTX (RADV NAVI31)".to_string()),
            driver: Some("Mesa 26.2.5".to_string()),
            hardware_note: None,
            bench: Some(LlamaBenchSummary {
                extra_settings: Default::default(),
                source: "llama-bench-import".to_string(),
                build_commit: "efa8709".to_string(),
                build_number: 13132,
                backends: "Vulkan".to_string(),
                model_type: "qwen2 3B Q4_K - Medium".to_string(),
                model_size_bytes: 2_098_976_768,
                model_n_params: 3_397_103_616,
                flash_attn: true,
                type_k: "f16".to_string(),
                type_v: "f16".to_string(),
                n_batch: 2048,
                n_ubatch: 512,
                gpu_info: Some("AMD Radeon RX 7900 XTX (RADV NAVI31)".to_string()),
                cpu_info: None,
                power_profile: None,
                tests: vec![
                    BenchTestResult {
                        test: "pp512".to_string(),
                        n_prompt: 512,
                        n_gen: 0,
                        n_depth: 0,
                        avg_ts: 5200.5,
                        stddev_ts: 12.1,
                        samples: 3,
                    },
                    BenchTestResult {
                        test: "pp2048".to_string(),
                        n_prompt: 2048,
                        n_gen: 0,
                        n_depth: 0,
                        avg_ts: 4800.0,
                        stddev_ts: 15.0,
                        samples: 3,
                    },
                    BenchTestResult {
                        test: "tg128".to_string(),
                        n_prompt: 0,
                        n_gen: 128,
                        n_depth: 0,
                        avg_ts: 245.3,
                        stddev_ts: 0.4,
                        samples: 3,
                    },
                    BenchTestResult {
                        test: "tg128@d4096".to_string(),
                        n_prompt: 0,
                        n_gen: 128,
                        n_depth: 4096,
                        avg_ts: 221.0,
                        stddev_ts: 0.9,
                        samples: 3,
                    },
                ],
            }),
            profile: None,
        }
    }

    #[test]
    fn accepts_valid_v1_and_v2_entries() {
        let errs = validate_entry(&sample_v1_entry());
        assert!(errs.is_empty(), "unexpected v1 errors: {errs:?}");

        let errs = validate_entry(&sample_v2_import_entry());
        assert!(errs.is_empty(), "unexpected v2 errors: {errs:?}");
    }

    #[test]
    fn rejects_invalid_schema_and_software_gpu() {
        let mut entry = sample_v1_entry();
        entry.schema_version = 99;
        entry.gpu.as_mut().unwrap().name = "llvmpipe (LLVM 19.1.0)".to_string();
        entry.gpu.as_mut().unwrap().device_type = "CPU / Software".to_string();
        let errs = validate_entry(&entry);
        assert!(errs.iter().any(|e| e.contains("schema_version")));
        assert!(errs.iter().any(|e| e.contains("software Vulkan renderer")));

        let mut import = sample_v2_import_entry();
        import.gpu_name = Some("SwiftShader Device".to_string());
        let errs = validate_entry(&import);
        assert!(errs.iter().any(|e| e.contains("software Vulkan renderer")));
    }

    #[test]
    fn rejects_inconsistent_profile_totals_and_non_vulkan_bench() {
        let mut entry = sample_v1_entry();
        entry.profile.as_mut().unwrap().total_gpu_ms = 500.0;
        let errs = validate_entry(&entry);
        assert!(errs.iter().any(|e| e.contains("does not match")));

        let mut bench_entry = sample_v2_import_entry();
        bench_entry.bench.as_mut().unwrap().backends = "CUDA".to_string();
        let errs = validate_entry(&bench_entry);
        assert!(errs.iter().any(|e| e.contains("must include Vulkan")));
    }

    #[test]
    fn rejects_duplicate_shapes_and_mislabeled_tests() {
        let mut entry = sample_v2_import_entry();
        let tests = &mut entry.bench.as_mut().unwrap().tests;
        tests.push(tests[0].clone());
        tests[1].test = "other".into();
        let errors = validate_entry(&entry);
        assert!(errors.iter().any(|e| e.contains("Duplicate")));
        assert!(errors.iter().any(|e| e.contains("pp2048")));
    }

    #[test]
    fn rejects_non_standard_bench_configs() {
        let mut bad_fa = sample_v2_import_entry();
        bad_fa.bench.as_mut().unwrap().flash_attn = false;
        let errs = validate_entry(&bad_fa);
        assert!(errs.iter().any(|e| e.contains("flash_attn=true")));

        let mut bad_model = sample_v2_import_entry();
        bad_model.bench.as_mut().unwrap().model_n_params = 1_500_000_000;
        let errs = validate_entry(&bad_model);
        assert!(errs.iter().any(|e| e.contains("Qwen2.5-3B-Instruct")));

        let mut bad_quant = sample_v2_import_entry();
        bad_quant.bench.as_mut().unwrap().model_type = "qwen2 3B Q4_K - Small".to_string();
        bad_quant.bench.as_mut().unwrap().model_size_bytes = 1_900_000_000;
        let errs = validate_entry(&bad_quant);
        assert!(errs.iter().any(|e| e.contains("Qwen2.5-3B-Instruct Q4_K_M")));

        let mut bad_reps = sample_v2_import_entry();
        bad_reps.bench.as_mut().unwrap().tests[0].samples = 1;
        let errs = validate_entry(&bad_reps);
        assert!(errs.iter().any(|e| e.contains("expected >= 3")));

        let mut missing_test = sample_v2_import_entry();
        missing_test.bench.as_mut().unwrap().tests.pop();
        let errs = validate_entry(&missing_test);
        assert!(errs.iter().any(|e| e.contains("missing required test 'tg128@d4096'")));
    }

    #[test]
    fn validates_file_names_and_slugify() {
        assert!(validate_file_name("amd-rx-6800-xt-radv.json").is_ok());
        assert!(validate_file_name("intel_arc_b580.json").is_ok());
        assert!(validate_file_name("Bad Name.json").is_err());
        assert!(validate_file_name(".json").is_err());

        let slug = slugify_filename("AMD Radeon RX 6800 XT (RADV NAVI21)", Some("radv"), "llama");
        assert!(validate_file_name(&slug).is_ok());
        assert_eq!(slug, "amd-radeon-rx-6800-xt-radv-navi21-llama.json");
    }

    #[test]
    fn compares_only_matching_context_pairs_from_the_same_run() {
        let mut bench = sample_v2_import_entry().bench.unwrap();
        let mut deep = bench.tests[0].clone();
        deep.test = "pp512@d4096".into();
        deep.n_depth = 4096;
        deep.avg_ts = 125.0;
        bench.tests[0].avg_ts = 100.0;
        bench.tests.insert(0, deep);
        assert_eq!(context_change(&bench, 512, 0), "125.00 (+25.0%, n=3)");
        assert_eq!(context_change(&bench, 2048, 0), "-");
        assert_eq!(context_change(&bench, 0, 128), "221.00 (-9.9%, n=3)");

        bench.tests[0].samples = 4;
        assert_eq!(context_change(&bench, 512, 0), "-");
        bench.tests[0].samples = 2;
        bench.tests[1].samples = 2;
        assert_eq!(context_change(&bench, 512, 0), "-");
    }

    #[test]
    fn renders_both_bench_and_profile_tables() {
        let profile_only = LoadedEntry {
            file_name: "rx6800xt-whisper.json".to_string(),
            entry: sample_v1_entry(),
        };
        let bench_import = LoadedEntry {
            file_name: "rx7900xtx-llama.json".to_string(),
            entry: sample_v2_import_entry(),
        };

        let md = render_readme(&[profile_only, bench_import]);
        assert!(md.contains("| - | - | 221.00 (-9.9%, n=3) | No profile |"));
        assert!(!md.contains("[AMD Radeon RX 6800 XT (RADV NAVI21)]"));
        assert!(md.contains("| AMD Radeon RX 7900 XTX (RADV NAVI31) | Mesa 26.2.5 / Linux | - | - | 5200.50 | 4800.00 | 245.30 | 221.00 | `efa8709` | [rx7900xtx-llama.json](rx7900xtx-llama.json) |"));
        assert!(md.contains("| AMD Radeon RX 6800 XT (RADV NAVI21) | Mesa 26.2.5-arch1.1 / Linux | Yes | No | `whisper-large-v3-turbo-q5_0` | 100.00 | `MUL_MAT` (70.0%), `FLASH_ATTN_EXT` (30.0%) | [rx6800xt-whisper.json](rx6800xt-whisper.json) |"));
        assert!(md.contains("Option 1: Stock `llama.cpp` (no `vk-evolve` binary needed)"));
    }

    #[test]
    fn keeps_reported_hardware_separate_from_diagnostics() {
        let mut entry = sample_v2_import_entry();
        entry.gpu_name = Some("Intel Arc B580".to_string());
        entry.hardware_note = Some("The contributor reported ReBAR enabled.".to_string());
        assert!(validate_entry(&entry).is_empty());
        let md = render_readme(&[LoadedEntry {
            file_name: "b580.json".to_string(),
            entry: entry.clone(),
        }]);
        assert!(md.contains("| Intel Arc B580 | Mesa 26.2.5 / Linux | - | - |"));
        assert!(md.contains("**Intel Arc B580** The contributor reported ReBAR enabled."));

        entry.gpu = sample_v1_entry().gpu;
        assert!(validate_entry(&entry).iter().any(|e| e.contains("hardware_note")));
        entry.gpu = None;
        entry.hardware_note = Some("First line\nSecond line".to_string());
        assert!(validate_entry(&entry).iter().any(|e| e.contains("hardware_note")));
    }

    #[test]
    fn validates_checked_in_leaderboard_entries() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("results/leaderboard");
        let entries = load_and_validate_dir(&dir).expect("checked-in leaderboard should be valid");
        assert!(!entries.is_empty());
        let readme = fs::read_to_string(dir.join("README.md")).unwrap();
        assert_eq!(render_readme(&entries), readme.replace("\r\n", "\n"));
    }

    #[test]
    fn selects_export_gpu_with_precedence() {
        let mut sw = sample_v1_entry().gpu.unwrap();
        sw.index = 0;
        sw.name = "llvmpipe".to_string();
        sw.device_type = "CPU / Software".to_string();

        let mut igpu = sample_v1_entry().gpu.unwrap();
        igpu.index = 1;
        igpu.name = "AMD Radeon Graphics".to_string();
        igpu.device_type = "Integrated GPU".to_string();

        let mut dgpu = sample_v1_entry().gpu.unwrap();
        dgpu.index = 2;
        dgpu.name = "AMD Radeon RX 6800 XT".to_string();
        dgpu.device_type = "Discrete GPU".to_string();

        let devices = vec![sw, igpu, dgpu];

        let picked = select_export_gpu(&devices, None, None).unwrap().unwrap();
        assert_eq!(picked.index, 2);

        let picked = select_export_gpu(&devices, None, Some("1,2"))
            .unwrap()
            .unwrap();
        assert_eq!(picked.index, 1);

        let picked = select_export_gpu(&devices, Some(0), Some("1"))
            .unwrap()
            .unwrap();
        assert_eq!(picked.index, 0);

        assert!(select_export_gpu(&devices, Some(9), None).is_err());
    }

    #[test]
    fn trims_exported_signatures() {
        let mut profile = sample_v1_entry().profile.unwrap();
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
