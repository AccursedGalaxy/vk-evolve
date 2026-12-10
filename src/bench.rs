use crate::leaderboard::{BenchTestResult, LlamaBenchSummary};
use flate2::read::GzDecoder;
use serde::Deserialize;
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
            return Err(format!("Refusing unsafe zip entry path: {}", entry.name()));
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

#[derive(Debug, Deserialize)]
struct RawLlamaBenchRow {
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
    #[serde(default)]
    type_k: String,
    #[serde(default)]
    type_v: String,
    #[serde(default)]
    flash_attn: i32,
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
    samples_ts: Vec<f64>,
}

fn format_test_label(n_prompt: u32, n_gen: u32, n_depth: u32) -> String {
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

    let first = &rows[0];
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

    Ok(LlamaBenchSummary {
        source: source.to_string(),
        build_commit: first.build_commit.trim().to_string(),
        build_number: first.build_number,
        backends: first.backends.trim().to_string(),
        model_type: first.model_type.trim().to_string(),
        model_size_bytes: first.model_size,
        model_n_params: first.model_n_params,
        flash_attn: first.flash_attn != 0,
        type_k: if first.type_k.is_empty() {
            "f16".to_string()
        } else {
            first.type_k.clone()
        },
        type_v: if first.type_v.is_empty() {
            "f16".to_string()
        } else {
            first.type_v.clone()
        },
        n_batch: first.n_batch,
        n_ubatch: first.n_ubatch,
        gpu_info: (!first.gpu_info.trim().is_empty()).then(|| first.gpu_info.trim().to_string()),
        cpu_info: (!first.cpu_info.trim().is_empty()).then(|| first.cpu_info.trim().to_string()),
        power_profile,
        tests,
    })
}

/// Best-effort read of Linux `amdgpu` power profile (`auto / BOOTUP_DEFAULT`, `manual / COMPUTE`, etc.).
pub fn detect_power_profile() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let drm = fs::read_dir("/sys/class/drm").ok()?;
        let mut cards: Vec<PathBuf> = drm
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("card") && !n.contains('-'))
            })
            .collect();
        cards.sort();

        for card in cards {
            let dev = card.join("device");
            let level_path = dev.join("power_dpm_force_performance_level");
            let Ok(level) = fs::read_to_string(&level_path) else {
                continue;
            };
            let level = level.trim().to_string();
            let mode = fs::read_to_string(dev.join("pp_power_profile_mode"))
                .ok()
                .and_then(|txt| {
                    txt.lines()
                        .find(|l| l.contains('*'))
                        .and_then(|l| l.split_whitespace().nth(1))
                        .map(|s| s.trim_end_matches(['*', ':']).to_string())
                });
            return match mode {
                Some(m) if !m.is_empty() => Some(format!("{level} / {m}")),
                _ => Some(level),
            };
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Parse `llama-bench --list-devices` output and return the `VulkanN` token matching `gpu_name`.
pub fn parse_list_devices_match(output: &str, gpu_name: &str) -> Option<String> {
    let needle = gpu_name.trim().to_ascii_lowercase();
    if needle.is_empty() {
        return None;
    }
    for line in output.lines() {
        let trimmed = line.trim();
        let Some((dev_id, rest)) = trimmed.split_once(':') else {
            continue;
        };
        let dev_id = dev_id.trim();
        if !dev_id.starts_with("Vulkan") {
            continue;
        }
        if rest.to_ascii_lowercase().contains(&needle) {
            return Some(dev_id.to_string());
        }
    }
    None
}

pub fn resolve_llama_device_arg(bin: &Path, gpu_name: &str) -> Option<String> {
    let mut cmd = Command::new(bin);
    configure_llama_env(&mut cmd, bin);
    let out = cmd.arg("--list-devices").output().ok()?;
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
            Some("Vulkan1")
        );
        assert_eq!(parse_list_devices_match(out, "NVIDIA RTX 4090"), None);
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
}
