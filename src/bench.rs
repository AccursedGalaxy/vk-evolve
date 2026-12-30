use crate::leaderboard::{BenchTestResult, LlamaBenchSummary};
use crate::vulkan::DeviceReport;
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Duration;

pub const DEFAULT_WORKLOAD: &str = "llama-qwen2.5-3b-q4_k_m";
pub const LLAMA_CPP_TAG: &str = "b13132";

pub const DEFAULT_MODEL_FILENAME: &str = "qwen2.5-3b-instruct-q4_k_m.gguf";
pub const DEFAULT_MODEL_URL: &str = "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/7dabda4d13d513e3e842b20f0d435c732f172cbe/qwen2.5-3b-instruct-q4_k_m.gguf";
pub const DEFAULT_MODEL_SHA256: &str =
    "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d";

#[derive(Debug, Clone, Copy)]
pub struct ReleaseAsset {
    pub file_name: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub is_zip: bool,
}

pub fn llama_release_asset(os: &str, arch: &str) -> Option<ReleaseAsset> {
    match (os, arch) {
        ("linux", "x86_64") => Some(ReleaseAsset {
            file_name: "llama-b13132-bin-ubuntu-vulkan-x64.tar.gz",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b13132/llama-b13132-bin-ubuntu-vulkan-x64.tar.gz",
            sha256: "96e875d4870a1d0607132b4447a19ef01ea1551f51c25515e97ff4fbf6ad5b2f",
            is_zip: false,
        }),
        ("linux", "aarch64") => Some(ReleaseAsset {
            file_name: "llama-b13132-bin-ubuntu-vulkan-arm64.tar.gz",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b13132/llama-b13132-bin-ubuntu-vulkan-arm64.tar.gz",
            sha256: "000aa90ee03c28ccdbec8056675185f18f23177b9e172e24b3e3ec3ae66b6758",
            is_zip: false,
        }),
        ("windows", "x86_64") => Some(ReleaseAsset {
            file_name: "llama-b13132-bin-win-vulkan-x64.zip",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b13132/llama-b13132-bin-win-vulkan-x64.zip",
            sha256: "19059082b3e4d7bc300a0283c15238fb0e3050d366195a4d1248df429b3c33fa",
            is_zip: true,
        }),
        ("windows", "aarch64") => Some(ReleaseAsset {
            file_name: "llama-b13132-bin-win-vulkan-arm64.zip",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b13132/llama-b13132-bin-win-vulkan-arm64.zip",
            sha256: "10c90483f123b7406226da11a4820dce89648ac5c032a294f92209352bd9986d",
            is_zip: true,
        }),
        _ => None,
    }
}

pub fn default_cache_dir() -> PathBuf {
    if cfg!(windows) {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            return PathBuf::from(local).join("vk-evolve");
        }
        if let Some(profile) = std::env::var_os("USERPROFILE") {
            return PathBuf::from(profile).join(".cache").join("vk-evolve");
        }
    } else {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME")
            && !xdg.is_empty()
        {
            return PathBuf::from(xdg).join("vk-evolve");
        }
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(".cache").join("vk-evolve");
        }
    }
    PathBuf::from(".vk-evolve-cache")
}

fn llama_bench_binary_name() -> &'static str {
    if cfg!(windows) {
        "llama-bench.exe"
    } else {
        "llama-bench"
    }
}

fn find_file_recursive(dir: &Path, target_name: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() {
            if path.file_name().and_then(|s| s.to_str()) == Some(target_name) {
                return Some(path);
            }
        } else if path.is_dir()
            && let Some(found) = find_file_recursive(&path, target_name)
        {
            return Some(found);
        }
    }
    None
}

pub fn resolve_llama_bench(
    explicit: Option<&Path>,
    cache_dir: &Path,
    allow_download: bool,
) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("llama-bench binary not found at {}", p.display()));
    }

    let bin_name = llama_bench_binary_name();
    let extract_dir = cache_dir.join("llama-cpp").join(LLAMA_CPP_TAG);
    if let Some(found) = find_file_recursive(&extract_dir, bin_name) {
        return Ok(found);
    }

    if !allow_download {
        let local_build = PathBuf::from("build/llama.cpp/build/bin").join(bin_name);
        if local_build.is_file() {
            return Ok(local_build);
        }
        return Err(format!(
            "No cached or local llama-bench found and --no-download is set. Pass --llama-bench <path> or omit --no-download to fetch pinned {LLAMA_CPP_TAG}."
        ));
    }

    let asset = llama_release_asset(std::env::consts::OS, std::env::consts::ARCH).ok_or_else(
        || {
            format!(
                "No prebuilt llama.cpp Vulkan release asset configured for {}/{}. Pass --llama-bench <path>.",
                std::env::consts::OS,
                std::env::consts::ARCH
            )
        },
    )?;

    let archives_dir = cache_dir.join("downloads");
    let archive_path = archives_dir.join(asset.file_name);
    if !archive_path.is_file() {
        eprintln!(
            "Downloading official llama.cpp Vulkan release ({}) -> {}",
            asset.file_name,
            archive_path.display()
        );
        download_with_sha256(asset.url, &archive_path, asset.sha256)?;
    }

    eprintln!(
        "Extracting {} -> {}",
        asset.file_name,
        extract_dir.display()
    );
    if asset.is_zip {
        extract_zip(&archive_path, &extract_dir)?;
    } else {
        extract_tar_gz(&archive_path, &extract_dir)?;
    }

    find_file_recursive(&extract_dir, bin_name).ok_or_else(|| {
        format!(
            "Extracted {} but could not locate {} inside {}",
            asset.file_name,
            bin_name,
            extract_dir.display()
        )
    })
}

pub fn resolve_model(
    explicit: Option<&Path>,
    cache_dir: &Path,
    allow_download: bool,
) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!("Model file not found at {}", p.display()));
    }

    let cached = cache_dir.join("models").join(DEFAULT_MODEL_FILENAME);
    if cached.is_file() {
        return Ok(cached);
    }

    let local_model = PathBuf::from("build/models").join(DEFAULT_MODEL_FILENAME);
    if local_model.is_file() {
        return Ok(local_model);
    }

    if !allow_download {
        return Err(
            "No cached or local Qwen2.5-3B-Instruct-Q4_K_M GGUF found and --no-download is set. Pass --model <path> or omit --no-download."
                .to_string(),
        );
    }

    eprintln!(
        "Downloading standard benchmark model ({}, ~1.96 GiB) -> {}",
        DEFAULT_MODEL_FILENAME,
        cached.display()
    );
    download_with_sha256(DEFAULT_MODEL_URL, &cached, DEFAULT_MODEL_SHA256)?;
    Ok(cached)
}

fn download_with_sha256(url: &str, dest: &Path, expected_sha256: &str) -> Result<(), String> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }

    let part_path = dest.with_extension("part");
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .build();
    let agent: ureq::Agent = config.into();

    let response = agent
        .get(url)
        .header("User-Agent", concat!("vk-evolve/", env!("CARGO_PKG_VERSION")))
        .call()
        .map_err(|e| format!("HTTP request failed for {url}: {e}"))?;

    let total_bytes: Option<u64> = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok());

    let mut reader = response.into_body().into_reader();
    let mut out = File::create(&part_path)
        .map_err(|e| format!("Failed to create {}: {e}", part_path.display()))?;
    let mut hasher = Sha256::new();

    let mut buf = vec![0u8; 64 * 1024];
    let mut downloaded: u64 = 0;
    let mut next_report: u64 = 16 * 1024 * 1024;

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Download read error for {url}: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| format!("Failed writing {}: {e}", part_path.display()))?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;
        if downloaded >= next_report {
            if let Some(total) = total_bytes {
                eprintln!(
                    "  ... {:.1} / {:.1} MiB",
                    downloaded as f64 / (1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0)
                );
            } else {
                eprintln!("  ... {:.1} MiB", downloaded as f64 / (1024.0 * 1024.0));
            }
            next_report += 32 * 1024 * 1024;
        }
    }
    out.flush()
        .map_err(|e| format!("Failed flushing {}: {e}", part_path.display()))?;
    drop(out);

    let actual_sha256 = hex_lower(&hasher.finalize());
    if !actual_sha256.eq_ignore_ascii_case(expected_sha256) {
        let _ = fs::remove_file(&part_path);
        return Err(format!(
            "SHA-256 mismatch for {}: expected {}, got {}",
            dest.display(),
            expected_sha256,
            actual_sha256
        ));
    }

    fs::rename(&part_path, dest)
        .map_err(|e| format!("Failed moving {} to {}: {e}", part_path.display(), dest.display()))?;
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn safe_archive_join(base: &Path, rel: &Path) -> Result<PathBuf, String> {
    let mut out = base.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => out.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("Refusing unsafe archive path: {}", rel.display()));
            }
        }
    }
    Ok(out)
}

#[cfg(any(unix, test))]
fn validate_relative_symlink(link_target: &Path) -> Result<(), String> {
    if link_target.is_absolute() {
        return Err(format!(
            "Refusing absolute symlink target: {}",
            link_target.display()
        ));
    }
    for comp in link_target.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(format!(
                "Refusing unsafe symlink target: {}",
                link_target.display()
            ));
        }
    }
    Ok(())
}

fn configure_llama_env(cmd: &mut Command, bin: &Path) {
    #[cfg(target_os = "linux")]
    if let Some(dir) = bin.parent()
        && !dir.as_os_str().is_empty()
    {
        let mut paths = vec![dir.to_path_buf()];
        if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(paths) {
            cmd.env("LD_LIBRARY_PATH", joined);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (cmd, bin);
}

fn extract_tar_gz(archive: &Path, dest: &Path) -> Result<(), String> {
    fs::create_dir_all(dest).map_err(|e| format!("Failed to create {}: {e}", dest.display()))?;
    let file =
        File::open(archive).map_err(|e| format!("Failed to open {}: {e}", archive.display()))?;
    let gz = GzDecoder::new(file);
    let mut tar = tar::Archive::new(gz);
    for entry_res in tar
        .entries()
        .map_err(|e| format!("Failed reading tar {}: {e}", archive.display()))?
    {
        let mut entry =
            entry_res.map_err(|e| format!("Corrupt tar entry in {}: {e}", archive.display()))?;
        let rel = entry
            .path()
            .map_err(|e| format!("Invalid tar entry path: {e}"))?
            .into_owned();
        let target = safe_archive_join(dest, &rel)?;
        let entry_type = entry.header().entry_type();
        if entry_type.is_dir() {
            fs::create_dir_all(&target)
                .map_err(|e| format!("Failed creating dir {}: {e}", target.display()))?;
        } else if entry_type.is_file() {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating dir {}: {e}", parent.display()))?;
            }
            entry
                .unpack(&target)
                .map_err(|e| format!("Failed unpacking {}: {e}", target.display()))?;
        } else if entry_type.is_symlink() {
            #[cfg(unix)]
            {
                let link_target = entry
                    .link_name()
                    .map_err(|e| format!("Invalid symlink target in {}: {e}", archive.display()))?
                    .ok_or_else(|| format!("Missing symlink target for {}", rel.display()))?
                    .into_owned();
                validate_relative_symlink(&link_target)?;
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("Failed creating dir {}: {e}", parent.display()))?;
                }
                if target.exists() || target.symlink_metadata().is_ok() {
                    let _ = fs::remove_file(&target);
                }
                std::os::unix::fs::symlink(&link_target, &target)
                    .map_err(|e| format!("Failed creating symlink {}: {e}", target.display()))?;
            }
        }
    }
    Ok(())
}

fn extract_zip(archive: &Path, dest: &Path) -> Result<(), String> {
    fs::create_dir_all(dest).map_err(|e| format!("Failed to create {}: {e}", dest.display()))?;
    let file =
        File::open(archive).map_err(|e| format!("Failed to open {}: {e}", archive.display()))?;
    let mut zip = zip::ZipArchive::new(file)
        .map_err(|e| format!("Failed reading zip {}: {e}", archive.display()))?;
    for i in 0..zip.len() {
        let mut entry = zip
            .by_index(i)
            .map_err(|e| format!("Failed reading zip entry {i}: {e}"))?;
        let Some(rel) = entry.enclosed_name() else {
            return Err(format!("ZIP entry {i} has an unsafe or invalid path"));
        };
        let target = safe_archive_join(dest, &rel)?;
        if entry.is_dir() {
            fs::create_dir_all(&target)
                .map_err(|e| format!("Failed creating dir {}: {e}", target.display()))?;
        } else {
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating dir {}: {e}", parent.display()))?;
            }
            let mut out = File::create(&target)
                .map_err(|e| format!("Failed creating {}: {e}", target.display()))?;
            io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Failed extracting {}: {e}", target.display()))?;
        }
    }
    Ok(())
}

#[derive(Debug, Deserialize, PartialEq)]
struct RunConfig {
    #[serde(default)]
    build_commit: String,
    #[serde(default)]
    build_number: u64,
    #[serde(default)]
    cpu_info: String,
    #[serde(default)]
    gpu_info: String,
    #[serde(default)]
    backends: String,
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    model_size: u64,
    #[serde(default)]
    model_n_params: u64,
    #[serde(default)]
    n_batch: u32,
    #[serde(default)]
    n_ubatch: u32,
    type_k: String,
    type_v: String,
    flash_attn: i32,
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct RawLlamaBenchRow {
    #[serde(flatten)]
    config: RunConfig,
    #[serde(default)]
    n_prompt: u32,
    #[serde(default)]
    n_gen: u32,
    #[serde(default)]
    n_depth: u32,
    #[serde(default)]
    avg_ts: f64,
    #[serde(default)]
    stddev_ts: f64,
    #[serde(default)]
    samples_ns: Option<Vec<u64>>,
    #[serde(default)]
    samples_ts: Vec<f64>,
}

pub(crate) fn format_test_label(n_prompt: u32, n_gen: u32, n_depth: u32) -> String {
    let base = match (n_prompt, n_gen) {
        (p, 0) if p > 0 => format!("pp{p}"),
        (0, g) if g > 0 => format!("tg{g}"),
        (p, g) => format!("pg{p}+{g}"),
    };
    if n_depth > 0 {
        format!("{base}@d{n_depth}")
    } else {
        base
    }
}

/// Extract and parse a `llama-bench -o json` array, tolerating leading/trailing non-JSON log lines.
pub fn parse_llama_bench_json(
    raw: &str,
    source: &str,
    power_profile: Option<String>,
) -> Result<LlamaBenchSummary, String> {
    let rows = parse_rows(raw)?;
    summarize_rows(rows, source, power_profile)
}

fn parse_rows(raw: &str) -> Result<Vec<RawLlamaBenchRow>, String> {
    let start = raw
        .find('[')
        .ok_or_else(|| "No JSON array found in llama-bench output".to_string())?;
    let end = raw
        .rfind(']')
        .ok_or_else(|| "Unterminated JSON array in llama-bench output".to_string())?;
    if end <= start {
        return Err("Empty JSON slice in llama-bench output".to_string());
    }

    let rows: Vec<RawLlamaBenchRow> = serde_json::from_str(&raw[start..=end])
        .map_err(|e| format!("Failed to parse llama-bench JSON: {e}"))?;
    if rows.is_empty() {
        return Err("llama-bench JSON contained zero test rows".to_string());
    }
    Ok(rows)
}

fn summarize_rows(
    mut rows: Vec<RawLlamaBenchRow>,
    source: &str,
    power_profile: Option<String>,
) -> Result<LlamaBenchSummary, String> {
    for row in &mut rows {
        // llama-bench includes per-test timing fields alongside launch settings.
        for field in ["test_time", "avg_ns", "stddev_ns"] {
            row.config.extra.remove(field);
        }
    }
    let first = &rows[0].config;
    if !matches!(first.flash_attn, 0 | 1) {
        return Err("Select Flash Attention explicitly with -fa 0 or -fa 1.".into());
    }
    for (i, row) in rows.iter().enumerate() {
        if &row.config != first {
            return Err(format!(
                "Row {} uses different benchmark settings. Import one configuration at a time.",
                i + 1
            ));
        }
        if row.samples_ts.iter().any(|s| !s.is_finite() || *s <= 0.0) {
            return Err(format!("Row {} has an invalid throughput sample.", i + 1));
        }
        if let Some(times) = &row.samples_ns
            && times.len() != row.samples_ts.len()
        {
            return Err(format!(
                "Row {} has {} timing samples and {} throughput samples.",
                i + 1,
                times.len(),
                row.samples_ts.len()
            ));
        }
        if !row.samples_ts.is_empty() {
            // Stock llama-bench rounds individual samples to six significant digits.
            let tolerance = row.avg_ts.abs() * 0.000005;
            if row.samples_ts.iter().all(|s| *s < row.avg_ts - tolerance)
                || row.samples_ts.iter().all(|s| *s > row.avg_ts + tolerance)
            {
                return Err(format!(
                    "Row {} reports an average outside its throughput sample range.",
                    i + 1
                ));
            }
        }
    }
    let tests: Vec<BenchTestResult> = rows
        .iter()
        .map(|r| BenchTestResult {
            test: format_test_label(r.n_prompt, r.n_gen, r.n_depth),
            n_prompt: r.n_prompt,
            n_gen: r.n_gen,
            n_depth: r.n_depth,
            avg_ts: r.avg_ts,
            stddev_ts: r.stddev_ts,
            samples: if r.samples_ts.is_empty() {
                1
            } else {
                r.samples_ts.len()
            },
        })
        .collect();

    let summary = LlamaBenchSummary {
        source: source.to_string(),
        build_commit: first.build_commit.trim().to_string(),
        build_number: first.build_number,
        backends: first.backends.trim().to_string(),
        model_type: first.model_type.trim().to_string(),
        model_size_bytes: first.model_size,
        model_n_params: first.model_n_params,
        flash_attn: first.flash_attn == 1,
        type_k: first.type_k.clone(),
        type_v: first.type_v.clone(),
        extra_settings: first.extra.clone(),
        n_batch: first.n_batch,
        n_ubatch: first.n_ubatch,
        gpu_info: (!first.gpu_info.trim().is_empty()).then(|| first.gpu_info.trim().to_string()),
        cpu_info: (!first.cpu_info.trim().is_empty()).then(|| first.cpu_info.trim().to_string()),
        power_profile,
        tests,
    };
    let mut errors = Vec::new();
    crate::leaderboard::validate_run(&summary, &mut errors);
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    Ok(summary)
}

/// Best-effort read of Linux `amdgpu` power profile (`auto / BOOTUP_DEFAULT`, `manual / COMPUTE`, etc.).
pub fn detect_power_profile(gpu: &DeviceReport) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        read_power_profile(Path::new("/sys/class/drm"), gpu)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = gpu;
        None
    }
}

#[cfg(target_os = "linux")]
fn read_power_profile(root: &Path, gpu: &DeviceReport) -> Option<String> {
    if gpu.vendor_id != 0x1002 {
        return None;
    }
    let mut matched = None;
    for entry in fs::read_dir(root).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let Some(index) = name.to_str()?.strip_prefix("card") else {
            continue;
        };
        if index.parse::<u32>().is_err() {
            continue;
        }
        let dev = entry.path().join("device");
        let pci_id = |file: &str| {
            let value = fs::read_to_string(dev.join(file)).ok()?;
            u32::from_str_radix(value.trim().trim_start_matches("0x"), 16).ok()
        };
        if pci_id("vendor") == Some(gpu.vendor_id) && pci_id("device") == Some(gpu.device_id) {
            if matched.is_some() {
                return None;
            }
            matched = Some(dev);
        }
    }
    let dev = matched?;
    let level = fs::read_to_string(dev.join("power_dpm_force_performance_level")).ok()?;
    let level = level.trim();
    let mode = fs::read_to_string(dev.join("pp_power_profile_mode")).ok();
    let active = mode
        .as_deref()
        .and_then(|s| s.lines().find(|line| line.contains('*')))
        .and_then(|line| line.split_whitespace().nth(1))
        .map(|s| s.trim_end_matches(['*', ':']));
    match active {
        Some(m) if !m.is_empty() => Some(format!("{level} / {m}")),
        _ => Some(level.to_owned()),
    }
}

/// Parse `llama-bench --list-devices` output and return the `VulkanN` token matching `gpu_name`.
fn parse_list_devices_match(output: &str, gpu_name: &str) -> Result<String, String> {
    let mut matches = output.lines().filter_map(|line| {
        let (id, description) = line.trim().split_once(':')?;
        id.strip_prefix("Vulkan")?.parse::<u32>().ok()?;
        let description = description.trim();
        let name = description
            .rsplit_once(" (")
            .filter(|(_, suffix)| suffix.ends_with("MiB free)"))
            .map_or(description, |(name, _)| name);
        (!name.is_empty() && name.eq_ignore_ascii_case(gpu_name.trim())).then_some(id)
    });
    let Some(id) = matches.next() else {
        return Err(format!(
            "No Vulkan device named '{gpu_name}' in --list-devices."
        ));
    };
    if matches.next().is_some() {
        return Err(format!(
            "Multiple Vulkan devices share the name '{gpu_name}'. --gpu <index> can't tell them apart. Set GGML_VK_VISIBLE_DEVICES to one index and omit --gpu."
        ));
    }
    Ok(id.to_string())
}

pub fn resolve_llama_device_arg(bin: &Path, gpu_name: &str) -> Result<String, String> {
    let mut cmd = Command::new(bin);
    configure_llama_env(&mut cmd, bin);
    let out = cmd
        .arg("--list-devices")
        .output()
        .map_err(|e| format!("Could not list devices for {} ({e}).", bin.display()))?;
    if !out.status.success() {
        return Err(format!(
            "{} --list-devices failed ({}).",
            bin.display(),
            out.status
        ));
    }
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    parse_list_devices_match(&combined, gpu_name)
}

pub fn run_llama_bench_json(
    bin: &Path,
    model: &Path,
    dev_arg: Option<&str>,
    reps: u32,
    delay_secs: u32,
) -> Result<String, String> {
    let mut cmd = Command::new(bin);
    configure_llama_env(&mut cmd, bin);
    cmd.arg("-m")
        .arg(model)
        .args(["-fa", "1"])
        .args(["-p", "512,2048"])
        .args(["-n", "128"])
        .args(["-d", "0,4096"])
        .args(["-r", &reps.to_string()])
        .args(["--delay", &delay_secs.to_string()])
        .args(["-o", "json"]);

    if let Some(dev) = dev_arg {
        cmd.args(["-dev", dev]);
    }

    let output = cmd
        .output()
        .map_err(|e| format!("Failed to run {}: {e}", bin.display()))?;

    if !output.status.success() {
        return Err(format!(
            "llama-bench exited with {}:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub fn run_llama_bench_perf_log(
    bin: &Path,
    model: &Path,
    dev_arg: Option<&str>,
) -> Result<String, String> {
    let mut cmd = Command::new(bin);
    configure_llama_env(&mut cmd, bin);
    cmd.env("GGML_VK_PERF_LOGGER", "1")
        .arg("-m")
        .arg(model)
        .args(["-fa", "1"])
        .args(["-p", "512"])
        .args(["-n", "32"])
        .args(["-r", "1"]);

    if let Some(dev) = dev_arg {
        cmd.args(["-dev", dev]);
    }

    let output = cmd
        .output()
        .map_err(|e| format!("Failed to run perf-logger pass on {}: {e}", bin.display()))?;

    if !output.status.success() {
        return Err(format!(
            "llama-bench perf-logger pass exited with {}:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    Ok(format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ))
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchCompareRow {
    pub test: String,
    pub samples: usize,
    pub baseline_avg_ts: f64,
    pub baseline_stddev_ts: f64,
    pub candidate_avg_ts: f64,
    pub candidate_stddev_ts: f64,
    pub delta_ts: f64,
    pub delta_pct: f64,
    pub speedup: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchComparison {
    pub os: String,
    pub arch: String,
    pub gpu: DeviceReport,
    pub baseline_binary: String,
    pub candidate_binary: String,
    pub reps: u32,
    pub delay_secs: u32,
    pub baseline: LlamaBenchSummary,
    pub candidate: LlamaBenchSummary,
    pub rows: Vec<BenchCompareRow>,
}

pub fn compare_summaries(
    baseline: &LlamaBenchSummary,
    candidate: &LlamaBenchSummary,
) -> Result<Vec<BenchCompareRow>, String> {
    for run in [baseline, candidate] {
        let mut errors = Vec::new();
        crate::leaderboard::validate_run(run, &mut errors);
        if !errors.is_empty() {
            return Err(errors.join("\n"));
        }
    }
    if baseline.model_type != candidate.model_type
        || baseline.model_size_bytes != candidate.model_size_bytes
        || baseline.model_n_params != candidate.model_n_params
        || baseline.backends != candidate.backends
        || baseline.gpu_info != candidate.gpu_info
        || baseline.cpu_info != candidate.cpu_info
        || baseline.flash_attn != candidate.flash_attn
        || baseline.type_k != candidate.type_k
        || baseline.type_v != candidate.type_v
        || baseline.n_batch != candidate.n_batch
        || baseline.n_ubatch != candidate.n_ubatch
        || baseline.extra_settings != candidate.extra_settings
    {
        return Err("Baseline and candidate settings differ. Use the same model, hardware and benchmark options.".into());
    }

    let mut rows = Vec::with_capacity(baseline.tests.len());
    for b in &baseline.tests {
        let Some(c) = candidate.tests.iter().find(|t| t.test == b.test) else {
            return Err(format!(
                "Candidate benchmark output is missing test '{}'",
                b.test
            ));
        };
        if b.samples != c.samples {
            return Err(format!("Sample counts differ for {}.", b.test));
        }
        let delta_ts = c.avg_ts - b.avg_ts;
        let delta_pct = (delta_ts / b.avg_ts) * 100.0;
        let speedup = c.avg_ts / b.avg_ts;
        rows.push(BenchCompareRow {
            test: b.test.clone(),
            samples: b.samples,
            baseline_avg_ts: b.avg_ts,
            baseline_stddev_ts: b.stddev_ts,
            candidate_avg_ts: c.avg_ts,
            candidate_stddev_ts: c.stddev_ts,
            delta_ts,
            delta_pct,
            speedup,
        });
    }

    for c in &candidate.tests {
        if !baseline.tests.iter().any(|b| b.test == c.test) {
            return Err(format!(
                "Candidate benchmark output contains extra test '{}' not present in baseline",
                c.test
            ));
        }
    }

    Ok(rows)
}

fn parse_run(raw: &str) -> Result<LlamaBenchSummary, String> {
    let rows = parse_rows(raw)?;
    let config = &rows[0].config;
    let commit = config.build_commit.trim();
    if commit.len() < 7 || !commit.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("Use a build with a recorded Git commit.".into());
    }
    if config.gpu_info.trim().is_empty()
        || config.cpu_info.trim().is_empty()
        || config.model_size == 0
        || config.model_n_params == 0
        || config.n_batch == 0
        || config.n_ubatch == 0
    {
        return Err("Missing hardware, model size or batch settings.".into());
    }
    for (i, row) in rows.iter().enumerate() {
        let n = row.samples_ts.len();
        if n == 0 {
            return Err(format!("Missing throughput samples in row {}.", i + 1));
        }
        let mean = row.samples_ts.iter().sum::<f64>() / n as f64;
        let variance = row
            .samples_ts
            .iter()
            .map(|x| (x - mean).powi(2))
            .sum::<f64>()
            / (n - 1).max(1) as f64;
        // Individual samples have six significant digits, summaries six decimals.
        let tolerance = mean.abs() * 1e-5 + 1e-6;
        if !mean.is_finite()
            || !variance.is_finite()
            || (row.avg_ts - mean).abs() > tolerance
            || (row.stddev_ts - variance.sqrt()).abs() > tolerance
        {
            return Err(format!(
                "Mean or spread disagrees with samples in row {}.",
                i + 1
            ));
        }
    }
    summarize_rows(rows, "llama-bench-import", None)
}

#[derive(Serialize)]
struct PatchComparison {
    stock_first: BenchCompareRow,
    patched_first: Option<BenchCompareRow>,
    assessment: &'static str,
}

fn assess(first: &BenchCompareRow, reverse: Option<&BenchCompareRow>) -> &'static str {
    if first.samples < 3 {
        return "too few samples";
    }
    if reverse.is_some_and(|r| r.delta_ts * first.delta_ts < 0.0) {
        return "direction changed";
    }
    for row in std::iter::once(first).chain(reverse) {
        if row.delta_ts.abs() <= row.baseline_stddev_ts + row.candidate_stddev_ts {
            return "overlapping spread";
        }
    }
    if reverse.is_none() {
        "repeat in reverse"
    } else if first.delta_ts > 0.0 {
        "faster in both"
    } else {
        "slower in both"
    }
}

pub fn compare_files(
    stock: &Path,
    patched: &Path,
    reverse: &[PathBuf],
    json: bool,
) -> Result<String, String> {
    use std::fmt::Write;
    let mut runs = Vec::new();
    let mut captures = std::collections::HashSet::new();
    for path in [stock, patched]
        .into_iter()
        .chain(reverse.iter().map(PathBuf::as_path))
    {
        let raw = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if !captures.insert(Sha256::digest(raw.trim())) {
            return Err("Duplicate file. Use a separate capture for each run.".into());
        }
        runs.push(parse_run(&raw).map_err(|e| format!("{}: {e}", path.display()))?);
    }
    let baseline = &runs[0];
    if runs
        .iter()
        .any(|r| r.build_commit != baseline.build_commit || r.build_number != baseline.build_number)
    {
        return Err(
            "Build revisions differ. Apply the patch to a copy of the stock commit.".into(),
        );
    }
    let forward = compare_summaries(baseline, &runs[1])?;
    let backward = match &runs[2..] {
        [] => Vec::new(),
        [patched_first, stock_last] => {
            compare_summaries(baseline, stock_last)?;
            compare_summaries(stock_last, patched_first)?
        }
        _ => return Err("Supply both reverse runs, patched first.".into()),
    };
    let rows: Vec<_> = forward
        .into_iter()
        .map(|first| {
            let second = backward.iter().find(|r| r.test == first.test).cloned();
            PatchComparison {
                assessment: assess(&first, second.as_ref()),
                stock_first: first,
                patched_first: second,
            }
        })
        .collect();
    if json {
        return serde_json::to_string_pretty(&serde_json::json!({
            "stock": baseline, "rows": rows,
        }))
        .map_err(|e| e.to_string());
    }
    let mut out = format!(
        "{} · {} · `{}` · FA {} · KV {}/{}\n\n",
        baseline.gpu_info.as_deref().unwrap_or_default(),
        baseline.model_type,
        baseline.build_commit,
        u8::from(baseline.flash_attn),
        baseline.type_k,
        baseline.type_v
    );
    out.push_str(
        "| Test | n/run | Stock t/s | Patched t/s | Stock first | Patched first | Assessment |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---|\n");
    for pair in rows {
        let r = pair.stock_first;
        let second = pair.patched_first.as_ref();
        let _ = writeln!(
            out,
            "| {} | {} | {:.2} ± {:.2} | {:.2} ± {:.2} | {:+.2}% | {} | {} |",
            r.test,
            r.samples,
            r.baseline_avg_ts,
            r.baseline_stddev_ts,
            r.candidate_avg_ts,
            r.candidate_stddev_ts,
            r.delta_pct,
            second.map_or_else(|| "-".into(), |b| format!("{:+.2}%", b.delta_pct)),
            pair.assessment
        );
    }
    out.push_str("\nRates show the first pair. Changes are relative to stock. Spread is ±1 sample standard deviation. Check dispatch, correctness and clocks separately.");
    Ok(out)
}

pub fn format_compare_markdown(comp: &BenchComparison) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let _ = writeln!(out, "### Vulkan A/B Benchmark (`{}`)", comp.gpu.name);
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **OS / Driver:** `{}/{}` · `{}` `{}`",
        comp.os, comp.arch, comp.gpu.driver_name, comp.gpu.driver_info
    );
    let kv_label = if comp.baseline.type_k == comp.baseline.type_v {
        format!("`{}` KV", comp.baseline.type_k)
    } else {
        format!("`{}`/`{}` KV", comp.baseline.type_k, comp.baseline.type_v)
    };
    let _ = writeln!(
        out,
        "- **Model:** `{}` (`-fa {}`, {}, `-r {}`, `--delay {}`)",
        comp.baseline.model_type,
        if comp.baseline.flash_attn { 1 } else { 0 },
        kv_label,
        comp.reps,
        comp.delay_secs
    );
    let _ = writeln!(
        out,
        "- **Baseline:** `{}` (build `{}`)",
        comp.baseline.build_commit, comp.baseline.build_number
    );
    let _ = writeln!(
        out,
        "- **Candidate:** `{}` (build `{}`)",
        comp.candidate.build_commit, comp.candidate.build_number
    );
    match (&comp.baseline.power_profile, &comp.candidate.power_profile) {
        (Some(b), Some(c)) if b == c => {
            let _ = writeln!(out, "- **Power profile:** `{b}`");
        }
        (Some(b), Some(c)) => {
            let _ = writeln!(
                out,
                "- **Power profile:** baseline `{b}`, candidate `{c}` (changed between runs)"
            );
        }
        (Some(b), None) => {
            let _ = writeln!(out, "- **Power profile:** baseline `{b}`, candidate unknown");
        }
        (None, Some(c)) => {
            let _ = writeln!(out, "- **Power profile:** baseline unknown, candidate `{c}`");
        }
        (None, None) => {}
    }
    if comp.reps < 3 {
        let _ = writeln!(
            out,
            "- **Note:** Low sample count (`-r {}`); `±` stddev is not meaningful. Re-run with `-r 3` or higher before citing.",
            comp.reps
        );
    }
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Test | Baseline (t/s) | Candidate (t/s) | Delta | Speedup |"
    );
    let _ = writeln!(out, "| --- | ---: | ---: | ---: | ---: |");
    for r in &comp.rows {
        let _ = writeln!(
            out,
            "| `{}` | {:.2} ± {:.2} | {:.2} ± {:.2} | {:+.2}% | {:.2}x |",
            r.test,
            r.baseline_avg_ts,
            r.baseline_stddev_ts,
            r.candidate_avg_ts,
            r.candidate_stddev_ts,
            r.delta_pct,
            r.speedup
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_JSON: &str = r#"
ggml_vulkan: Found 1 Vulkan devices:
[
  {
    "build_commit": "efa8709",
    "build_number": 13132,
    "cpu_info": "AMD Ryzen 7 5800X 8-Core Processor",
    "gpu_info": "AMD Radeon RX 6800 XT (RADV NAVI21)",
    "backends": "Vulkan",
    "model_type": "qwen2 3B Q4_K - Medium",
    "model_size": 2098976768,
    "model_n_params": 3397103616,
    "n_batch": 2048,
    "n_ubatch": 512,
    "type_k": "f16",
    "type_v": "f16",
    "flash_attn": 1,
    "n_prompt": 512,
    "n_gen": 0,
    "n_depth": 0,
    "avg_ts": 3631.85,
    "stddev_ts": 10.2,
    "samples_ts": [3620.0, 3632.0, 3643.5]
  },
  {
    "build_commit": "efa8709",
    "build_number": 13132,
    "cpu_info": "AMD Ryzen 7 5800X 8-Core Processor",
    "gpu_info": "AMD Radeon RX 6800 XT (RADV NAVI21)",
    "backends": "Vulkan",
    "model_type": "qwen2 3B Q4_K - Medium",
    "model_size": 2098976768,
    "model_n_params": 3397103616,
    "n_batch": 2048,
    "n_ubatch": 512,
    "type_k": "f16",
    "type_v": "f16",
    "flash_attn": 1,
    "n_prompt": 0,
    "n_gen": 128,
    "n_depth": 4096,
    "avg_ts": 157.22,
    "stddev_ts": 0.4,
    "samples_ts": [156.8, 157.2, 157.6]
  }
]
"#;

    #[test]
    fn parses_llama_bench_json_with_log_prefix() {
        let summary = parse_llama_bench_json(
            SAMPLE_JSON,
            "vk-evolve-bench",
            Some("auto / BOOTUP_DEFAULT".to_string()),
        )
        .expect("should parse");
        assert_eq!(summary.build_commit, "efa8709");
        assert_eq!(summary.backends, "Vulkan");
        assert!(summary.flash_attn);
        assert_eq!(summary.tests.len(), 2);
        assert_eq!(summary.tests[0].test, "pp512");
        assert_eq!(summary.tests[0].samples, 3);
        assert_eq!(summary.tests[1].test, "tg128@d4096");
        assert!((summary.tests[1].avg_ts - 157.22).abs() < 1e-6);
    }

    #[test]
    fn rejects_mixed_rows_and_duplicate_shapes() {
        let rows: serde_json::Value =
            serde_json::from_str(&SAMPLE_JSON[SAMPLE_JSON.find('[').unwrap()..]).unwrap();
        for field in [
            "build_commit",
            "model_type",
            "type_k",
            "gpu_info",
            "devices",
            "model_filename",
            "backends",
            "tensor_split",
        ] {
            let mut mixed = rows.clone();
            mixed[1][field] = "changed".into();
            assert!(
                parse_llama_bench_json(&mixed.to_string(), "import", None).is_err(),
                "{field}"
            );
        }
        for field in ["flash_attn", "n_gpu_layers", "n_ubatch", "n_threads"] {
            let mut mixed = rows.clone();
            mixed[1][field] = 0.into();
            assert!(
                parse_llama_bench_json(&mixed.to_string(), "import", None).is_err(),
                "{field}"
            );
        }
        let duplicate = serde_json::json!([rows[0], rows[0]]);
        assert!(parse_llama_bench_json(&duplicate.to_string(), "import", None).is_err());
        let auto = SAMPLE_JSON.replace("\"flash_attn\": 1", "\"flash_attn\": -1");
        assert!(parse_llama_bench_json(&auto, "import", None).is_err());
    }

    #[test]
    fn checks_stock_sample_counts_and_rounded_throughput() {
        let mut rows: serde_json::Value =
            serde_json::from_str(&SAMPLE_JSON[SAMPLE_JSON.find('[').unwrap()..]).unwrap();
        rows[0]["samples_ns"] = serde_json::json!([82483000, 81993500, 81934400]);
        rows[0]["samples_ts"] = serde_json::json!([6207.34, 6244.4, 6248.9]);
        rows[0]["avg_ts"] = 6233.546225.into();
        let parse = |rows: &serde_json::Value| {
            parse_llama_bench_json(&rows.to_string(), "llama-bench-import", None)
        };
        assert_eq!(parse(&rows).unwrap().tests[0].samples, 3);

        rows[0]["samples_ns"] = serde_json::json!([82483000]);
        assert!(parse(&rows).unwrap_err().contains("timing samples"));
        rows[0]["samples_ts"] = serde_json::json!([6207.34]);
        rows[0]["avg_ts"] = 6207.3437.into();
        assert!(parse(&rows).is_ok());
        for avg in [6100.0, 6300.0] {
            rows[0]["avg_ts"] = avg.into();
            assert!(parse(&rows).unwrap_err().contains("sample range"));
        }
    }

    #[test]
    fn accepts_different_timings_and_keeps_paths_private() {
        let mut rows: serde_json::Value =
            serde_json::from_str(&SAMPLE_JSON[SAMPLE_JSON.find('[').unwrap()..]).unwrap();
        for i in 0..2 {
            rows[i]["test_time"] = format!("time {i}").into();
            rows[i]["avg_ns"] = (100 + i).into();
            rows[i]["samples_ns"] = serde_json::json!([100 + i, 200, 300]);
            rows[i]["model_filename"] = "/private/model.gguf".into();
        }
        let run = parse_llama_bench_json(&rows.to_string(), "import", None).unwrap();
        assert!(!serde_json::to_string(&run).unwrap().contains("/private"));
    }

    #[test]
    fn resolves_known_release_assets() {
        assert!(llama_release_asset("linux", "x86_64").is_some());
        assert!(llama_release_asset("linux", "aarch64").is_some());
        assert!(llama_release_asset("windows", "x86_64").is_some());
        assert!(llama_release_asset("windows", "aarch64").is_some());
        assert!(llama_release_asset("macos", "x86_64").is_none());
    }

    #[test]
    fn maps_gpu_name_from_list_devices() {
        let out = r#"
Available devices:
  Vulkan0: AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) (512 MiB, 400 MiB free)
  Vulkan1: AMD Radeon RX 7900 XTX (RADV NAVI31) (24560 MiB, 24000 MiB free)
"#;
        assert_eq!(
            parse_list_devices_match(out, "AMD Radeon RX 7900 XTX (RADV NAVI31)").as_deref(),
            Ok("Vulkan1")
        );
        assert!(parse_list_devices_match(out, "NVIDIA RTX 4090").is_err());
        assert!(parse_list_devices_match(out, "AMD Radeon RX 7900").is_err());
        let duplicates = format!("{out} Vulkan2: AMD Radeon RX 7900 XTX (RADV NAVI31)");
        let err = parse_list_devices_match(&duplicates, "AMD Radeon RX 7900 XTX (RADV NAVI31)")
            .unwrap_err();
        assert!(err.contains("--gpu <index>") && err.contains("share the name"));
    }

    struct TestDir(PathBuf);

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn test_dir(name: &str) -> TestDir {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("vk-evolve-{name}-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        TestDir(path)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn power_profile_needs_one_matching_pci_device() {
        let dir = test_dir("power");
        let root = &dir.0;
        let card = |index, id: &str, level: &str| {
            let dev = root.join(format!("card{index}/device"));
            fs::create_dir_all(&dev).unwrap();
            fs::write(dev.join("vendor"), "0x1002\n").unwrap();
            fs::write(dev.join("device"), id).unwrap();
            fs::write(dev.join("power_dpm_force_performance_level"), level).unwrap();
        };
        let gpu = sample_gpu();
        card(0, "0x1234", "auto");
        assert_eq!(read_power_profile(root, &gpu), None);
        card(1, "0x73bf", "manual");
        assert_eq!(read_power_profile(root, &gpu).as_deref(), Some("manual"));
        card(2, "0x73bf", "auto");
        assert_eq!(read_power_profile(root, &gpu), None);
    }

    #[test]
    fn extracts_deflated_zip_and_rejects_parent_paths() {
        let dir = test_dir("zip");
        let root = &dir.0;
        let archive = root.join("release.zip");
        let dest = root.join("extracted");
        let write_zip = |name: &str| {
            let mut writer = zip::ZipWriter::new(File::create(&archive).unwrap());
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated);
            writer.start_file(name, options).unwrap();
            writer.write_all(b"test data").unwrap();
            writer.finish().unwrap();
        };

        write_zip("bin/sample.txt");
        extract_zip(&archive, &dest).unwrap();
        assert_eq!(fs::read(dest.join("bin/sample.txt")).unwrap(), b"test data");

        write_zip("../outside.txt");
        assert!(extract_zip(&archive, &dest).is_err());
        assert!(!root.join("outside.txt").exists());
    }

    #[test]
    fn rejects_parent_dir_archive_paths() {
        let base = Path::new("/tmp/vk-evolve-test");
        assert!(safe_archive_join(base, Path::new("bin/llama-bench")).is_ok());
        assert!(safe_archive_join(base, Path::new("../evil")).is_err());
        assert!(safe_archive_join(base, Path::new("/etc/passwd")).is_err());
        assert!(validate_relative_symlink(Path::new("libllama.so.1.1.1")).is_ok());
        assert!(validate_relative_symlink(Path::new("../libevil.so")).is_err());
        assert!(validate_relative_symlink(Path::new("/usr/lib/libc.so")).is_err());
    }

    fn sample_gpu() -> DeviceReport {
        DeviceReport {
            index: 0,
            name: "AMD Radeon RX 6800 XT (RADV NAVI21)".to_string(),
            vendor: "AMD".to_string(),
            vendor_id: 0x1002,
            device_id: 0x73bf,
            device_type: "discrete".to_string(),
            api_version: "1.4.341".to_string(),
            driver_name: "radv".to_string(),
            driver_info: "Mesa 26.2.5".to_string(),
            vram_mib: 16384,
            host_visible_vram_mib: 16384,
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
            warnings: vec![],
            tips: vec![],
        }
    }

    #[test]
    fn compares_matching_summaries_and_formats_markdown() {
        let baseline = parse_llama_bench_json(
            SAMPLE_JSON,
            "vk-evolve-bench",
            Some("auto / BOOTUP_DEFAULT".to_string()),
        )
        .expect("baseline parse");
        let mut candidate = baseline.clone();
        candidate.build_commit = "patched1".to_string();
        candidate.tests[0].avg_ts = 4000.0;
        candidate.tests[1].avg_ts = 166.0;

        let rows = compare_summaries(&baseline, &candidate).expect("compare should succeed");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].test, "pp512");
        assert!((rows[0].delta_ts - (4000.0 - 3631.85)).abs() < 1e-6);
        assert!((rows[0].delta_pct - ((4000.0 - 3631.85) / 3631.85 * 100.0)).abs() < 1e-6);
        assert!((rows[0].speedup - (4000.0 / 3631.85)).abs() < 1e-6);

        let comp = BenchComparison {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            gpu: sample_gpu(),
            baseline_binary: "stock/llama-bench".to_string(),
            candidate_binary: "patched/llama-bench".to_string(),
            reps: 3,
            delay_secs: 1,
            baseline,
            candidate,
            rows,
        };
        let md = format_compare_markdown(&comp);
        assert!(md.contains("### Vulkan A/B Benchmark (`AMD Radeon RX 6800 XT (RADV NAVI21)`)"));
        assert!(md.contains("- **Baseline:** `efa8709` (build `13132`)"));
        assert!(md.contains("- **Candidate:** `patched1` (build `13132`)"));
        assert!(md.contains("- **Power profile:** `auto / BOOTUP_DEFAULT`"));
        assert!(md.contains("| `pp512` | 3631.85 ± 10.20 | 4000.00 ± 10.20 | +10.14% | 1.10x |"));
        assert!(md.contains("| `tg128@d4096` | 157.22 ± 0.40 | 166.00 ± 0.40 | +5.58% | 1.06x |"));
    }

    #[test]
    fn compare_rejects_mismatched_or_zero_baseline_tests() {
        let baseline = parse_llama_bench_json(SAMPLE_JSON, "vk-evolve-bench", None).unwrap();
        let mut missing = baseline.clone();
        missing.tests.pop();
        assert!(compare_summaries(&baseline, &missing).is_err());

        let mut extra = baseline.clone();
        let mut extra_row = extra.tests[0].clone();
        extra_row.test = "pp4096".to_string();
        extra.tests.push(extra_row);
        assert!(compare_summaries(&baseline, &extra).is_err());

        let mut zero_base = baseline.clone();
        zero_base.tests[0].avg_ts = 0.0;
        assert!(compare_summaries(&zero_base, &baseline).is_err());
    }

    #[test]
    fn rejects_incomparable_or_invalid_candidates() {
        let base = parse_llama_bench_json(SAMPLE_JSON, "compare", None).unwrap();
        let changes: &[fn(&mut LlamaBenchSummary)] = &[
            |r| r.tests[0].avg_ts = 0.0,
            |r| r.tests[1].samples = 2,
            |r| r.tests.push(r.tests[0].clone()),
            |r| r.tests[0].stddev_ts = f64::NAN,
            |r| r.flash_attn = false,
            |r| r.gpu_info = None,
            |r| r.n_batch = 1024,
            |r| r.type_v = "q8_0".into(),
            |r| r.model_size_bytes += 1,
            |r| {
                r.extra_settings.insert("n_gpu_layers".into(), 0.into());
            },
        ];
        for change in changes {
            let mut candidate = base.clone();
            change(&mut candidate);
            assert!(compare_summaries(&base, &candidate).is_err());
        }
    }

    #[test]
    fn format_compare_markdown_flags_power_profile_drift() {
        let baseline = parse_llama_bench_json(
            SAMPLE_JSON,
            "vk-evolve-bench",
            Some("auto / BOOTUP_DEFAULT".to_string()),
        )
        .unwrap();
        let mut candidate = baseline.clone();
        candidate.power_profile = Some("manual / COMPUTE".to_string());
        let rows = compare_summaries(&baseline, &candidate).unwrap();
        let comp = BenchComparison {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            gpu: sample_gpu(),
            baseline_binary: "a".to_string(),
            candidate_binary: "b".to_string(),
            reps: 3,
            delay_secs: 1,
            baseline,
            candidate,
            rows,
        };
        let md = format_compare_markdown(&comp);
        assert!(md.contains("changed between runs"));
        assert!(!md.contains("Low sample count"));
    }

    #[test]
    fn format_compare_markdown_warns_on_low_reps() {
        let baseline = parse_llama_bench_json(SAMPLE_JSON, "vk-evolve-bench", None).unwrap();
        let candidate = baseline.clone();
        let rows = compare_summaries(&baseline, &candidate).unwrap();
        let mut comp = BenchComparison {
            os: "linux".to_string(),
            arch: "x86_64".to_string(),
            gpu: sample_gpu(),
            baseline_binary: "a".to_string(),
            candidate_binary: "b".to_string(),
            reps: 1,
            delay_secs: 1,
            baseline,
            candidate,
            rows,
        };
        let md1 = format_compare_markdown(&comp);
        assert!(md1.contains("Low sample count (`-r 1`)"));

        comp.reps = 2;
        let md2 = format_compare_markdown(&comp);
        assert!(md2.contains("Low sample count (`-r 2`)"));

        comp.reps = 3;
        let md3 = format_compare_markdown(&comp);
        assert!(!md3.contains("Low sample count"));
    }
}
