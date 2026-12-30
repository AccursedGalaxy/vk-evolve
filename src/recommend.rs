use crate::checkout::{self, Compatibility};
use crate::perf_log::ProfileSummary;
use crate::vulkan::DeviceReport;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::Path;

pub const EMBEDDED_MANIFEST_JSON: &str = include_str!("../patches/manifest.json");

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PatchManifest {
    pub schema_version: u32,
    pub raw_base_url: String,
    pub patches: Vec<PatchEntry>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PatchStatus {
    MergedUpstream,
    UpstreamPrOpen,
    Unsubmitted,
    Experimental,
}

impl PatchStatus {
    pub fn label(&self) -> &'static str {
        match self {
            PatchStatus::MergedUpstream => "merged_upstream",
            PatchStatus::UpstreamPrOpen => "upstream_pr_open",
            PatchStatus::Unsubmitted => "unsubmitted",
            PatchStatus::Experimental => "experimental",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VerificationLevel {
    HardwareVerified,
    CorrectnessOnly,
    StaticOnly,
}

impl VerificationLevel {
    pub fn label(&self) -> &'static str {
        match self {
            VerificationLevel::HardwareVerified => "hardware_verified",
            VerificationLevel::CorrectnessOnly => "correctness_only",
            VerificationLevel::StaticOnly => "static_only",
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BatchMode {
    #[default]
    Any,
    Decode,
    Prefill,
    SmallBatch,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct PatchRequires {
    #[serde(default)]
    pub fp16: Option<bool>,
    #[serde(default)]
    pub int_dot: Option<bool>,
    #[serde(default)]
    pub coopmat: Option<bool>,
    #[serde(default)]
    pub bf16: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct PatchMatch {
    #[serde(default)]
    pub vendors: Vec<String>,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub device_ids: Vec<String>,
    #[serde(default)]
    pub os: Vec<String>,
    #[serde(default)]
    pub drivers: Vec<String>,
    #[serde(default)]
    pub uma: Option<bool>,
    #[serde(default)]
    pub requires: PatchRequires,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MaskedPrefill {
    head_dim: u64,
    query_rows: u64,
    min_kv: u64,
    max_kv: u64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PatchPort {
    pub base_commit: String,
    pub patch_path: String,
    pub report_path: String,
    pub verification: VerificationLevel,
    pub expected_gain: String,
    pub verified_on: Vec<String>,
    pub notes: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PatchEntry {
    #[serde(default)]
    pub ports: Vec<PatchPort>,
    pub id: String,
    pub repo: String,
    pub title: String,
    pub patch_path: String,
    pub report_path: String,
    pub base_commit: String,
    pub status: PatchStatus,
    pub upstream_pr: Option<String>,
    pub merged_commit: Option<String>,
    #[serde(rename = "match")]
    pub match_rules: PatchMatch,
    pub target_ops: Vec<String>,
    #[serde(default)]
    pub target_types: Vec<String>,
    #[serde(default)]
    pub batch_mode: BatchMode,
    pub masked_prefill: Option<MaskedPrefill>,
    pub expected_gain: String,
    pub verification: VerificationLevel,
    pub verified_on: Vec<String>,
    pub conflicts_with: Vec<String>,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct EnvironmentCheck {
    pub severity: String,
    pub id: String,
    pub message: String,
    pub action: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MatchedPatch {
    pub compatibility: Compatibility,
    pub id: String,
    pub repo: String,
    pub title: String,
    pub status: PatchStatus,
    pub verification: VerificationLevel,
    pub verified_on: Vec<String>,
    pub base_commit: String,
    pub patch_path: String,
    pub patch_url: String,
    pub report_path: String,
    pub upstream_pr: Option<String>,
    pub merged_commit: Option<String>,
    pub target_ops: Vec<String>,
    pub expected_gain: String,
    pub conflicts_with: Vec<String>,
    pub notes: String,
    pub matched_profile_ops: Vec<String>,
    pub matched_profile_share_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProfileContext {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_blocks: Option<usize>,
    pub total_gpu_ms: f64,
    pub top_ops: Vec<String>,
    pub signature_detail: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecommendReport {
    pub schema_version: u32,
    pub os: String,
    pub arch: String,
    pub gpu: DeviceReport,
    pub repo_filter: Option<String>,
    pub profile_context: Option<ProfileContext>,
    pub environment_checks: Vec<EnvironmentCheck>,
    pub saved_doctor: bool,
    pub checkout_commit: Option<String>,
    pub applicable_patches: Vec<MatchedPatch>,
    pub skipped_patches: Vec<MatchedPatch>,
    pub merged_upstream: Vec<MatchedPatch>,
    pub next_commands: Vec<String>,
}

pub fn load_manifest(path: Option<&Path>) -> Result<PatchManifest, String> {
    let raw = match path {
        Some(p) => fs::read_to_string(p)
            .map_err(|e| format!("Failed to read manifest {}: {e}", p.display()))?,
        None => EMBEDDED_MANIFEST_JSON.to_string(),
    };
    serde_json::from_str::<PatchManifest>(&raw)
        .map_err(|e| format!("Failed to parse patch manifest JSON: {e}"))
}

fn parse_device_id(s: &str) -> Option<u32> {
    let trimmed = s.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u32::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u32>().ok()
    }
}

fn matches_gpu(rules: &PatchMatch, gpu: &DeviceReport, os: &str) -> bool {
    if !rules.vendors.is_empty()
        && !rules
            .vendors
            .iter()
            .any(|v| v.eq_ignore_ascii_case(&gpu.vendor))
    {
        return false;
    }

    if !rules.architectures.is_empty() {
        let Some(arch) = gpu.architecture.as_deref() else {
            return false;
        };
        if !rules
            .architectures
            .iter()
            .any(|a| a.eq_ignore_ascii_case(arch))
        {
            return false;
        }
    }

    if !rules.device_ids.is_empty()
        && !rules
            .device_ids
            .iter()
            .filter_map(|id| parse_device_id(id))
            .any(|id| id == gpu.device_id)
    {
        return false;
    }

    if !rules.os.is_empty() && !rules.os.iter().any(|o| o.eq_ignore_ascii_case(os)) {
        return false;
    }

    if !rules.drivers.is_empty() {
        let drv = format!("{} {}", gpu.driver_name, gpu.driver_info).to_ascii_lowercase();
        if !rules
            .drivers
            .iter()
            .any(|d| drv.contains(&d.to_ascii_lowercase()))
        {
            return false;
        }
    }

    if let Some(uma) = rules.uma
        && gpu.uma != uma
    {
        return false;
    }

    if let Some(req) = rules.requires.fp16
        && gpu.fp16 != req
    {
        return false;
    }
    if let Some(req) = rules.requires.int_dot
        && gpu.int_dot != req
    {
        return false;
    }
    if let Some(req) = rules.requires.coopmat
        && gpu.coopmat != req
    {
        return false;
    }
    if let Some(req) = rules.requires.bf16
        && gpu.bf16 != Some(req)
    {
        return false;
    }

    true
}

fn build_environment_checks(
    gpu: &DeviceReport,
    os: &str,
    repo_filter: Option<&str>,
) -> Vec<EnvironmentCheck> {
    let mut checks = Vec::new();
    let name_lower = gpu.name.to_ascii_lowercase();
    let driver_lower = gpu.driver_name.to_ascii_lowercase();

    if gpu.device_type == "CPU / Software"
        || name_lower.contains("llvmpipe")
        || name_lower.contains("swiftshader")
    {
        checks.push(EnvironmentCheck {
            severity: "warning".to_string(),
            id: "software-renderer".to_string(),
            message: "Selected Vulkan device is a CPU software renderer.".to_string(),
            action: Some(
                "Install the native vendor Vulkan ICD and select the hardware GPU via GGML_VK_VISIBLE_DEVICES."
                    .to_string(),
            ),
        });
    }

    if driver_lower.contains("dozen") {
        checks.push(EnvironmentCheck {
            severity: "warning".to_string(),
            id: "microsoft-dozen".to_string(),
            message:
                "Microsoft Dozen (D3D12-to-Vulkan) layer detected; compute speed can drop sharply."
                    .to_string(),
            action: Some("Install native AMD, Intel, or NVIDIA Vulkan drivers.".to_string()),
        });
    }

    if gpu.bar1_trap {
        checks.push(EnvironmentCheck {
            severity: "warning".to_string(),
            id: "bar1-rebar-trap".to_string(),
            message: format!(
                "Small host-visible VRAM window ({} MiB of {} MiB); ReBAR appears disabled.",
                gpu.host_visible_vram_mib, gpu.vram_mib
            ),
            action: Some(
                "Enable Above 4G Decoding and ReBAR in BIOS, or test GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1."
                    .to_string(),
            ),
        });
    }

    if gpu.vendor_id == 0x1002
        && gpu.coopmat
        && gpu.bf16 == Some(false)
        && driver_lower.contains("radv")
    {
        checks.push(EnvironmentCheck {
            severity: "tip".to_string(),
            id: "radv-bf16-coopmat".to_string(),
            message: "AMD RADV with cooperative matrix but without VK_KHR_shader_bfloat16: bf16 matmuls fall back to scalar FP32."
                .to_string(),
            action: Some(
                "On Mesa 26.1+, test RADV_EXPERIMENTAL=bfloat16 if hardware bf16 precision fits your workload."
                    .to_string(),
            ),
        });
    }

    if gpu.vendor_id == 0x1002 && os == "linux" && !gpu.uma {
        checks.push(EnvironmentCheck {
            severity: "tip".to_string(),
            id: "amdgpu-dpm-clocks".to_string(),
            message: "Linux amdgpu default power profile (auto) can leave VRAM clocks low during short tg128 bursts."
                .to_string(),
            action: Some(
                "Compare stock vs. patched on the same power profile (check /sys/class/drm/card*/device/pp_dpm_mclk and pp_power_profile_mode)."
                    .to_string(),
            ),
        });
    }

    if gpu.vendor_id == 0x8086
        && gpu.device_id == 0x56A0
        && os.eq_ignore_ascii_case("windows")
        && repo_filter.is_none_or(|r| r.eq_ignore_ascii_case("llama.cpp"))
    {
        checks.push(EnvironmentCheck {
            severity: "tip".to_string(),
            id: "intel-a770-windows-fa0".to_string(),
            message: "On Windows Arc A770, stock Flash Attention runs on the scalar path and can be much slower than -fa 0."
                .to_string(),
            action: Some(
                "Test stock llama-bench with -fa 0 first (measured ~1,408 t/s vs. 695 t/s stock FA-on and 929 t/s patched FA-on on Qwen2.5-3B pp2048@d4096)."
                    .to_string(),
            ),
        });
    }

    if gpu.uma {
        checks.push(EnvironmentCheck {
            severity: "tip".to_string(),
            id: "uma-bandwidth".to_string(),
            message: "Integrated/unified memory GPU: token generation is memory-bandwidth bound."
                .to_string(),
            action: Some(
                "Verify dual-channel RAM, EXPO/XMP clocks, and sufficient BIOS UMA/VRAM allocation."
                    .to_string(),
            ),
        });
    }

    checks
}

fn parse_dim_n(tokens: &[&str]) -> Option<u64> {
    for tok in tokens {
        if let Some(val) = tok.strip_prefix("n=")
            && let Ok(n) = val.parse::<u64>()
        {
            return Some(n);
        }
    }
    None
}

fn attention_dims(tokens: &[&str], prefix: &str) -> Option<(u64, u64)> {
    let shape = tokens.iter().find_map(|t| t.strip_prefix(prefix))?;
    let mut dims = shape.trim_end_matches(',').strip_suffix(')')?.split(',');
    Some((dims.next()?.parse().ok()?, dims.next()?.parse().ok()?))
}

fn signature_matches_entry(sig: &str, entry: &PatchEntry) -> bool {
    let tokens: Vec<&str> = sig.split_whitespace().collect();
    if tokens.is_empty() {
        return false;
    }

    let op_targets: HashSet<String> = entry
        .target_ops
        .iter()
        .map(|s| s.to_ascii_uppercase())
        .collect();

    // Leading tokens can be a fused pair like `MUL_MAT_ADD MUL_MAT_VEC q4_K m=... n=1 k=...`.
    let first_op = tokens[0].to_ascii_uppercase();
    let second_op = tokens.get(1).map(|t| t.to_ascii_uppercase());
    let op_matched = op_targets.contains(&first_op)
        || second_op
            .as_deref()
            .is_some_and(|op| op_targets.contains(op));
    if !op_matched {
        return false;
    }

    if !entry.target_types.is_empty() {
        let type_targets: HashSet<String> = entry
            .target_types
            .iter()
            .map(|t| t.to_ascii_lowercase())
            .collect();
        let has_type = tokens
            .iter()
            .skip(1)
            .any(|tok| type_targets.contains(&tok.to_ascii_lowercase()));
        if !has_type {
            return false;
        }
    }

    if let Some(rule) = &entry.masked_prefill {
        let Some((width, kv)) = attention_dims(&tokens, "k(") else {
            return false;
        };
        if width != rule.head_dim
            || !(rule.min_kv..=rule.max_kv).contains(&kv)
            || attention_dims(&tokens, "q(") != Some((width, rule.query_rows))
            || attention_dims(&tokens, "v(") != Some((width, kv))
            || !attention_dims(&tokens, "m(").is_some_and(|(cols, rows)| cols > 0 && rows > 0)
        {
            return false;
        }
    }

    let is_mmv = first_op == "MUL_MAT_VEC" || second_op.as_deref() == Some("MUL_MAT_VEC");
    let n_dim = parse_dim_n(&tokens);

    match entry.batch_mode {
        BatchMode::Any => true,
        BatchMode::Decode => match n_dim {
            Some(n) => n == 1,
            None => is_mmv,
        },
        BatchMode::Prefill => {
            if is_mmv {
                return false;
            }
            n_dim.is_some_and(|n| n > 1)
        }
        BatchMode::SmallBatch => n_dim.is_some_and(|n| (2..=8).contains(&n)),
    }
}

fn match_profile_ops(
    entry: &PatchEntry,
    profile: Option<&ProfileSummary>,
) -> (Vec<String>, Option<f64>) {
    let Some(summary) = profile else {
        return (Vec::new(), None);
    };

    let rows = if !summary.by_signature.is_empty() {
        &summary.by_signature
    } else {
        &summary.by_family
    };

    let mut matched = Vec::new();
    let mut share = 0.0_f64;

    for op in rows {
        if signature_matches_entry(&op.name, entry) {
            matched.push(format!("{} ({:.1}%)", op.name, op.share_pct));
            share += op.share_pct;
        }
    }

    if matched.is_empty() {
        (matched, Some(0.0))
    } else {
        (matched, Some((share * 10.0).round() / 10.0))
    }
}

fn build_next_commands(
    gpu: &DeviceReport,
    os: &str,
    repo_filter: Option<&str>,
    profile: Option<&ProfileSummary>,
    applicable: &[MatchedPatch],
    checkout_commit: Option<&str>,
    doctor_json: Option<&Path>,
) -> Vec<String> {
    let mut cmds = Vec::new();
    let Some(repo) = repo_filter else {
        return cmds;
    };
    let is_windows = os.eq_ignore_ascii_case("windows");

    if profile.is_none() {
        if repo.eq_ignore_ascii_case("whisper.cpp") {
            cmds.push(
                "vk-evolve profile --workload whisper-custom -- whisper-cli -m models/<model>.bin -f samples/jfk.wav -t 8"
                    .to_string(),
            );
        } else if repo.eq_ignore_ascii_case("llama.cpp") {
            cmds.push(
                "vk-evolve profile -- llama-bench -m <model>.gguf -fa 1 -p 512,2048 -n 128 -d 0,4096 -r 1 --delay 1"
                    .to_string(),
            );
        }
    }

    let top_candidate = if profile.is_some() {
        applicable
            .iter()
            .find(|p| p.matched_profile_share_pct.unwrap_or(0.0) > 0.0)
    } else {
        applicable.first()
    };

    let Some(top) = top_candidate else {
        return cmds;
    };
    let Some(head) = checkout_commit else {
        let mut follow = format!(
            "vk-evolve recommend --repo {repo} --checkout <source-root> --gpu {}",
            gpu.index
        );
        if let Some(path) = doctor_json {
            // Replay runs on this host even when the saved report describes another OS.
            let path = path.to_string_lossy();
            let quoted = if cfg!(windows) {
                path.replace('\'', "''")
            } else {
                path.replace('\'', "'\\''")
            };
            follow.push_str(&format!(" --doctor-json '{quoted}'"));
        }
        if let Some(profile) = profile {
            follow.push_str(" --profile-log <log>");
            if let Some(skip) = profile.skipped_blocks {
                follow.push_str(&format!(" --skip-blocks {skip}"));
            }
        }
        cmds.push(follow);
        return cmds;
    };
    let revision = &head[..7];
    cmds.push(format!(
        "git -C <separate-copy-at-{revision}> apply --check <absolute-vk-evolve-dir>/{}",
        top.patch_path
    ));

    if top.repo == "llama.cpp" {
        let op_hint = top
            .target_ops
            .first()
            .map(String::as_str)
            .unwrap_or("MUL_MAT");
        if is_windows {
            cmds.push(format!(
                "& {{ $previous=$env:VK_INSTANCE_LAYERS; try {{ $env:VK_INSTANCE_LAYERS='VK_LAYER_KHRONOS_validation'; \
                 .\\test-backend-ops.exe test -b Vulkan{} -o {op_hint} -p '<narrow-regex>' \
                 }} finally {{ $env:VK_INSTANCE_LAYERS=$previous }} }}",
                gpu.index
            ));
            cmds.push(format!(
                "vk-evolve bench --gpu {} --llama-bench .\\stock-{}\\llama-bench.exe --compare .\\patched-{}\\llama-bench.exe --model <model>.gguf",
                gpu.index, revision, revision
            ));
        } else {
            cmds.push(format!(
                "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation ./benchmarks/safe_gpu_run.sh -- ./test-backend-ops test -b Vulkan{} -o {op_hint} -p '<narrow-regex>'",
                gpu.index
            ));
            cmds.push(format!(
                "vk-evolve bench --gpu {} --llama-bench ./stock-{}/llama-bench --compare ./patched-{}/llama-bench --model <model>.gguf",
                gpu.index, revision, revision
            ));
        }
    } else if top.repo == "whisper.cpp" {
        cmds.push(format!(
            "Compare stock vs. patched whisper-bench and whisper-cli built from the same base commit ({}) with ctest and VK_LAYER_KHRONOS_validation.",
            revision
        ));
    }

    cmds
}

fn rank_patches(patches: &mut [MatchedPatch], profiled: bool) {
    patches.sort_by(|a, b| {
        let share = |p: &MatchedPatch| {
            if profiled {
                p.matched_profile_share_pct.unwrap_or(0.0)
            } else {
                0.0
            }
        };
        let verified = |p: &MatchedPatch| p.verification == VerificationLevel::HardwareVerified;
        share(b)
            .total_cmp(&share(a))
            .then_with(|| verified(b).cmp(&verified(a)))
    });
}

pub fn build_recommendation(
    gpu: &DeviceReport,
    os: &str,
    arch: &str,
    manifest: &PatchManifest,
    repo_filter: Option<&str>,
    profile: Option<&ProfileSummary>,
    doctor_json: Option<&Path>,
) -> RecommendReport {
    let base_url = manifest.raw_base_url.trim_end_matches('/');
    let environment_checks = build_environment_checks(gpu, os, repo_filter);

    let mut applicable = Vec::new();
    let mut merged = Vec::new();

    for entry in &manifest.patches {
        if let Some(repo) = repo_filter
            && !entry.repo.eq_ignore_ascii_case(repo)
        {
            continue;
        }
        if !matches_gpu(&entry.match_rules, gpu, os) {
            continue;
        }

        let (matched_profile_ops, matched_profile_share_pct) = match_profile_ops(entry, profile);

        let item = MatchedPatch {
            compatibility: Compatibility::Unchecked,
            id: entry.id.clone(),
            repo: entry.repo.clone(),
            title: entry.title.clone(),
            status: entry.status.clone(),
            verification: entry.verification.clone(),
            verified_on: entry.verified_on.clone(),
            base_commit: entry.base_commit.clone(),
            patch_path: entry.patch_path.clone(),
            patch_url: format!("{base_url}/{}", entry.patch_path.trim_start_matches('/')),
            report_path: entry.report_path.clone(),
            upstream_pr: entry.upstream_pr.clone(),
            merged_commit: entry.merged_commit.clone(),
            target_ops: entry.target_ops.clone(),
            expected_gain: entry.expected_gain.clone(),
            conflicts_with: entry.conflicts_with.clone(),
            notes: entry.notes.clone(),
            matched_profile_ops,
            matched_profile_share_pct,
        };

        if entry.status == PatchStatus::MergedUpstream {
            merged.push(item);
        } else {
            applicable.push(item);
        }
    }

    rank_patches(&mut applicable, profile.is_some());

    let profile_context = profile.map(|p| {
        let signature_detail = !p.by_signature.is_empty();
        let note = if signature_detail {
            None
        } else {
            Some(
                "Profile has op-family totals only (no per-signature weight types or shapes); only batch_mode=any patches can match, while typed/batched patches report 0%."
                    .to_string(),
            )
        };
        ProfileContext {
            skipped_blocks: p.skipped_blocks,
            total_gpu_ms: p.total_gpu_ms,
            top_ops: p
                .by_family
                .iter()
                .take(5)
                .map(|op| format!("{} ({:.1}%)", op.name, op.share_pct))
                .collect(),
            signature_detail,
            note,
        }
    });

    let next_commands = build_next_commands(
        gpu, os, repo_filter, profile, &applicable, None, doctor_json,
    );

    RecommendReport {
        schema_version: 1,
        os: os.to_string(),
        arch: arch.to_string(),
        gpu: gpu.clone(),
        repo_filter: repo_filter.map(str::to_string),
        profile_context,
        environment_checks,
        saved_doctor: doctor_json.is_some(),
        checkout_commit: None,
        skipped_patches: Vec::new(),
        applicable_patches: applicable,
        merged_upstream: merged,
        next_commands,
    }
}

pub fn check_checkout(
    report: &mut RecommendReport,
    manifest: &PatchManifest,
    manifest_path: Option<&Path>,
    root: &Path,
    profile: Option<&ProfileSummary>,
) -> Result<(), String> {
    let head = checkout::revision(root)?;
    for mut patch in std::mem::take(&mut report.applicable_patches) {
        let entry = manifest
            .patches
            .iter()
            .find(|p| p.id == patch.id && p.repo == patch.repo)
            .ok_or_else(|| format!("Missing registry entry for {}", patch.id))?;
        patch.compatibility = checkout::check(root, &patch.patch_path, manifest_path)?;
        if matches!(
            patch.compatibility,
            Compatibility::Incompatible | Compatibility::Unavailable
        ) {
            for port in &entry.ports {
                let state = checkout::check(root, &port.patch_path, manifest_path)?;
                if state == Compatibility::Unavailable {
                    patch.compatibility = state;
                }
                if !matches!(
                    state,
                    Compatibility::Applies | Compatibility::AlreadyApplied
                ) {
                    continue;
                }
                patch.compatibility = state;
                patch.patch_path = port.patch_path.clone();
                patch.patch_url = format!(
                    "{}/{}",
                    manifest.raw_base_url.trim_end_matches('/'),
                    port.patch_path
                );
                patch.base_commit = port.base_commit.clone();
                patch.status = PatchStatus::Experimental;
                patch.report_path = port.report_path.clone();
                patch.verification = port.verification.clone();
                patch.verified_on = port.verified_on.clone();
                patch.expected_gain = port.expected_gain.clone();
                patch.upstream_pr = None;
                patch.notes = port.notes.clone();
                break;
            }
        }
        if patch.compatibility == Compatibility::Applies {
            report.applicable_patches.push(patch);
        } else {
            report.skipped_patches.push(patch);
        }
    }
    rank_patches(&mut report.applicable_patches, profile.is_some());
    report.next_commands = build_next_commands(
        &report.gpu,
        &report.os,
        report.repo_filter.as_deref(),
        profile,
        &report.applicable_patches,
        Some(&head),
        None,
    );
    report.checkout_commit = Some(head);
    Ok(())
}

fn print_patch_block(p: &MatchedPatch) {
    let profile_tag = match p.matched_profile_share_pct {
        Some(pct) if pct > 0.0 => format!(" | profile match: {pct:.1}% of logged GPU time"),
        Some(_) => " | profile match: 0.0% (not seen in profile log)".to_string(),
        None => String::new(),
    };
    println!(
        "  - {} [{} | {}]{}",
        p.id,
        p.status.label(),
        p.verification.label(),
        profile_tag
    );
    println!("    {} ({})", p.title, p.compatibility.label());
    println!("    Evidence on {}: {}", p.base_commit, p.expected_gain);
    if !p.verified_on.is_empty() {
        println!("    Verified on: {}", p.verified_on.join("; "));
    }
    println!("    Patch: {} (base {})", p.patch_path, p.base_commit);
    if !p.conflicts_with.is_empty() {
        println!("    Conflicts with: {}", p.conflicts_with.join(", "));
    }
    if let Some(pr) = &p.upstream_pr {
        println!("    Upstream PR: {pr}");
    }
    if !p.notes.is_empty() {
        println!("    Note: {}", p.notes);
    }
}

pub fn print_human(report: &RecommendReport) {
    if report.saved_doctor {
        println!("Using a saved device report.");
    }
    let arch_label = report.gpu.architecture.as_deref().unwrap_or("unknown-arch");
    let bf16_label = match report.gpu.bf16 {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    };
    println!(
        "vk-evolve recommend | [GPU {}] {} ({} / {})",
        report.gpu.index, report.gpu.name, report.gpu.vendor, arch_label
    );
    println!(
        "  Driver: {} {} | Subgroup: {} ({}..={}) | FP16: {} | IntDot: {} | CoopMat: {} | BF16: {}",
        report.gpu.driver_name,
        report.gpu.driver_info,
        report.gpu.subgroup_size,
        report.gpu.min_subgroup_size,
        report.gpu.max_subgroup_size,
        if report.gpu.fp16 { "yes" } else { "no" },
        if report.gpu.int_dot { "yes" } else { "no" },
        if report.gpu.coopmat { "yes" } else { "no" },
        bf16_label,
    );

    if let Some(ctx) = &report.profile_context {
        println!(
            "  Profile log: {:.2} ms total | top ops: {}",
            ctx.total_gpu_ms,
            ctx.top_ops.join(", ")
        );
        if let Some(note) = &ctx.note {
            println!("  [NOTE] {note}");
        }
    }

    if !report.environment_checks.is_empty() {
        println!("\nEnvironment checks:");
        for c in &report.environment_checks {
            println!("  [{}] {}", c.severity.to_ascii_uppercase(), c.message);
            if let Some(act) = &c.action {
                println!("        -> {act}");
            }
        }
    }

    if let Some(head) = &report.checkout_commit {
        println!("\nChecked working tree at {head}. Keep the installed build as a control.");
        for p in &report.skipped_patches {
            println!(
                "  Skipped {} ({}, base {})",
                p.id,
                p.compatibility.label(),
                p.base_commit
            );
        }
        println!("\nPatches that apply ({})", report.applicable_patches.len());
    } else {
        println!(
            "\nGPU matches ({}) — pass --repo and --checkout to check source compatibility.",
            report.applicable_patches.len()
        );
    }
    if report.applicable_patches.is_empty() {
        println!("  No candidates. Keep the current build.");
    } else if report.repo_filter.is_some() {
        for p in &report.applicable_patches {
            print_patch_block(p);
        }
    } else {
        let mut by_repo: BTreeMap<&str, Vec<&MatchedPatch>> = BTreeMap::new();
        for p in &report.applicable_patches {
            by_repo.entry(p.repo.as_str()).or_default().push(p);
        }
        for (repo, patches) in by_repo {
            println!("  [{repo}]");
            for p in patches {
                print_patch_block(p);
            }
        }
    }

    if !report.merged_upstream.is_empty() {
        println!(
            "\nAlready merged upstream ({}):",
            report.merged_upstream.len()
        );
        for p in &report.merged_upstream {
            let commit = p.merged_commit.as_deref().unwrap_or("merged");
            println!("  - {} ({}, commit {}): {}", p.id, p.repo, commit, p.title);
        }
    }

    if report.repo_filter.is_none() {
        println!("\nUse --repo llama.cpp or --repo whisper.cpp to see commands for that runtime.");
    } else if !report.next_commands.is_empty() {
        println!("\nNext commands:");
        for cmd in &report.next_commands {
            println!("  {cmd}");
        }
    } else if report.profile_context.is_some() && report.skipped_patches.is_empty() {
        println!("\nNo patch in the registry matched the profiled op signatures.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leaderboard::LeaderboardEntry;
    use crate::perf_log::{OpAggregate, ProfileSummary};
    use std::path::PathBuf;

    #[allow(clippy::too_many_arguments)]
    fn make_gpu(
        name: &str,
        vendor: &str,
        vendor_id: u32,
        device_id: u32,
        driver_name: &str,
        uma: bool,
        int_dot: bool,
        coopmat: bool,
        bf16: Option<bool>,
        architecture: Option<&str>,
    ) -> DeviceReport {
        DeviceReport {
            index: 0,
            name: name.to_string(),
            vendor: vendor.to_string(),
            vendor_id,
            device_id,
            device_type: if uma {
                "Integrated GPU".to_string()
            } else {
                "Discrete GPU".to_string()
            },
            api_version: "1.4.354".to_string(),
            driver_name: driver_name.to_string(),
            driver_info: String::new(),
            vram_mib: 16384,
            host_visible_vram_mib: 16384,
            uma,
            rebar: !uma,
            bar1_trap: false,
            subgroup_size: 32,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            shared_memory_bytes: 65536,
            fp16: true,
            int_dot,
            coopmat,
            bf16,
            architecture: architecture.map(str::to_string),
            warnings: Vec::new(),
            tips: Vec::new(),
        }
    }

    #[test]
    fn embedded_manifest_is_valid_and_files_exist() {
        let manifest = load_manifest(None).expect("embedded manifest should parse");
        assert_eq!(manifest.schema_version, 1);
        assert!(manifest.patches.len() >= 11);

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let ids: HashSet<&str> = manifest.patches.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(
            ids.len(),
            manifest.patches.len(),
            "patch IDs must be unique"
        );

        for p in &manifest.patches {
            for port in &p.ports {
                assert!(root.join(&port.report_path).is_file());
            }
            for path in std::iter::once(&p.patch_path).chain(p.ports.iter().map(|p| &p.patch_path))
            {
                let bytes = checkout::embedded(path).unwrap();
                assert!(!bytes.contains(&b'\r'), "unexpected CR in {path}");
                assert_eq!(bytes, fs::read(root.join(path)).unwrap());
            }
            assert!(
                root.join(&p.patch_path).is_file(),
                "missing patch_path: {}",
                p.patch_path
            );
            assert!(
                root.join(&p.report_path).is_file(),
                "missing report_path: {}",
                p.report_path
            );
            for conflict in &p.conflicts_with {
                assert!(
                    ids.contains(conflict.as_str()),
                    "patch {} references unknown conflict {}",
                    p.id,
                    conflict
                );
            }
        }
    }

    #[test]
    fn recommends_rdna2_patches_and_separates_merged_upstream() {
        let manifest = load_manifest(None).unwrap();
        let gpu = make_gpu(
            "AMD Radeon RX 6800 XT (RADV NAVI21)",
            "AMD",
            0x1002,
            0x73BF,
            "radv",
            false,
            true,
            false,
            Some(false),
            Some("AMD_RDNA2"),
        );

        let report =
            build_recommendation(&gpu, "linux", "x86_64", &manifest, Some("llama.cpp"), None, None);
        let merged_ids: Vec<&str> = report
            .merged_upstream
            .iter()
            .map(|p| p.id.as_str())
            .collect();
        assert!(merged_ids.contains(&"llama-flash-attn-rdna2"));

        let app_ids: Vec<&str> = report
            .applicable_patches
            .iter()
            .map(|p| p.id.as_str())
            .collect();
        assert!(app_ids.contains(&"llama-prefill-rdna2"));
        assert!(app_ids.contains(&"llama-moe-rdna2"));
        assert!(app_ids.contains(&"llama-tg128-rdna2"));
        assert!(app_ids.contains(&"llama-bf16-scalar"));
        assert!(!app_ids.contains(&"llama-rdna3-q6k-loop-prefetch"));
        assert!(!app_ids.contains(&"llama-flash-attn-a770"));
        assert!(
            report
                .next_commands
                .iter()
                .any(|c| c.contains("--checkout"))
        );
        assert!(
            report
                .next_commands
                .iter()
                .all(|c| !c.contains(" checkout ") && !c.contains("--compare"))
        );
    }

    #[test]
    fn recommends_rdna3_experimental_patches_and_radv_bf16_tip() {
        let manifest = load_manifest(None).unwrap();
        let gpu = make_gpu(
            "AMD Radeon RX 7900 XTX (RADV NAVI31)",
            "AMD",
            0x1002,
            0x744C,
            "radv",
            false,
            true,
            true,
            Some(false),
            Some("AMD_RDNA3"),
        );

        let report =
            build_recommendation(&gpu, "linux", "x86_64", &manifest, Some("llama.cpp"), None, None);
        let app_ids: Vec<&str> = report
            .applicable_patches
            .iter()
            .map(|p| p.id.as_str())
            .collect();
        assert!(app_ids.contains(&"llama-rdna3-q6k-loop-prefetch"));
        assert!(app_ids.contains(&"llama-rdna3-q6k-full-bm128"));
        assert!(app_ids.contains(&"llama-bf16-scalar"));
        assert!(!app_ids.contains(&"llama-prefill-rdna2"));
        assert!(
            report
                .environment_checks
                .iter()
                .any(|c| c.id == "radv-bf16-coopmat")
        );
    }

    fn a770() -> DeviceReport {
        make_gpu(
            "Intel(R) Arc(TM) A770 Graphics",
            "Intel",
            0x8086,
            0x56A0,
            "Intel Corporation",
            false,
            true,
            false,
            Some(false),
            Some("INTEL_ARC_ALCHEMIST"),
        )
    }

    #[test]
    fn matches_windows_a770_patch_only_on_windows_intel_a770() {
        let manifest = load_manifest(None).unwrap();
        let a770_win = a770();

        let report_win = build_recommendation(
            &a770_win,
            "windows",
            "x86_64",
            &manifest,
            Some("llama.cpp"),
            None,
            None,
        );
        assert!(
            report_win
                .applicable_patches
                .iter()
                .any(|p| p.id == "llama-flash-attn-a770")
        );
        assert!(
            report_win
                .environment_checks
                .iter()
                .any(|c| c.id == "intel-a770-windows-fa0")
        );
        assert!(
            build_next_commands(
                &a770_win,
                "windows",
                Some("llama.cpp"),
                None,
                &report_win.applicable_patches,
                Some("1234567"),
                None,
            )
            .iter()
            .any(|c| c.contains("try { $env:VK_INSTANCE_LAYERS=")
                && c.contains("finally { $env:VK_INSTANCE_LAYERS=$previous"))
        );

        let report_linux = build_recommendation(
            &a770_win,
            "linux",
            "x86_64",
            &manifest,
            Some("llama.cpp"),
            None,
            None,
        );
        assert!(
            !report_linux
                .applicable_patches
                .iter()
                .any(|p| p.id == "llama-flash-attn-a770")
        );
    }

    #[test]
    fn a770_baseline_has_no_eligible_attention_shapes() {
        let manifest = load_manifest(None).unwrap();
        let entry: LeaderboardEntry = serde_json::from_str(include_str!(
            "../results/leaderboard/intel-arc-a770-windows-llama.json"
        ))
        .unwrap();
        let profile = entry.profile.unwrap();
        let report = build_recommendation(
            &a770(),
            "windows",
            "x86_64",
            &manifest,
            Some("llama.cpp"),
            Some(&profile),
            None,
        );
        let patch = report
            .applicable_patches
            .iter()
            .find(|p| p.id == "llama-flash-attn-a770")
            .unwrap();
        assert_eq!(patch.matched_profile_share_pct, Some(0.0));
        assert!(report.next_commands.is_empty());
    }

    #[test]
    fn a770_requires_masked_prefill_in_the_patched_kv_range() {
        let manifest = load_manifest(None).unwrap();
        let patch = manifest
            .patches
            .iter()
            .find(|p| p.id == "llama-flash-attn-a770")
            .unwrap();
        for (width, rows, kv, mask, expected) in [
            (128, 512, 2048, 2048, true),
            (128, 512, 16384, 16384, true),
            (128, 512, 2047, 2047, false),
            (128, 512, 16385, 16385, false),
            (128, 1, 4608, 4608, false),
            (128, 512, 4608, 0, false),
            (64, 512, 4608, 4608, false),
        ] {
            let sig = format!(
                "FLASH_ATTN_EXT dst({width},16,{rows},1),  q({width},{rows},16,1),  k({width},{kv},2,1),  v({width},{kv},2,1),  m({mask},{rows},1,1)"
            );
            assert_eq!(signature_matches_entry(&sig, patch), expected, "{sig}");
        }
        assert!(!signature_matches_entry("FLASH_ATTN_EXT", patch));
    }

    #[test]
    fn decode_only_signature_matches_tg128_not_prefill_or_bf16() {
        let manifest = load_manifest(None).unwrap();
        let gpu = make_gpu(
            "AMD Radeon RX 6800 XT (RADV NAVI21)",
            "AMD",
            0x1002,
            0x73BF,
            "radv",
            false,
            true,
            false,
            Some(false),
            Some("AMD_RDNA2"),
        );
        let profile = ProfileSummary {
            skipped_blocks: None,
            blocks: 1,
            total_gpu_ms: 50.0,
            by_family: vec![OpAggregate {
                name: "MUL_MAT".to_string(),
                dispatches: 100,
                total_us: 50_000.0,
                avg_us: 500.0,
                share_pct: 100.0,
                max_gflops: None,
            }],
            by_signature: vec![OpAggregate {
                name: "MUL_MAT q4_K m=11008 n=1 k=2048".to_string(),
                dispatches: 100,
                total_us: 50_000.0,
                avg_us: 500.0,
                share_pct: 100.0,
                max_gflops: None,
            }],
            hints: Vec::new(),
        };

        let report = build_recommendation(
            &gpu,
            "linux",
            "x86_64",
            &manifest,
            Some("llama.cpp"),
            Some(&profile),
            None,
        );
        assert_eq!(report.applicable_patches[0].id, "llama-tg128-rdna2");
        assert_eq!(
            report.applicable_patches[0].matched_profile_share_pct,
            Some(100.0)
        );
        let prefill = report
            .applicable_patches
            .iter()
            .find(|p| p.id == "llama-prefill-rdna2")
            .unwrap();
        assert_eq!(prefill.matched_profile_share_pct, Some(0.0));
        let bf16 = report
            .applicable_patches
            .iter()
            .find(|p| p.id == "llama-bf16-scalar")
            .unwrap();
        assert_eq!(bf16.matched_profile_share_pct, Some(0.0));
    }

    #[test]
    fn unmatched_rope_only_profile_emits_no_patch_commands() {
        let manifest = load_manifest(None).unwrap();
        let gpu = make_gpu(
            "AMD Radeon RX 6800 XT (RADV NAVI21)",
            "AMD",
            0x1002,
            0x73BF,
            "radv",
            false,
            true,
            false,
            Some(false),
            Some("AMD_RDNA2"),
        );
        let profile = ProfileSummary {
            skipped_blocks: None,
            blocks: 1,
            total_gpu_ms: 10.0,
            by_family: vec![OpAggregate {
                name: "ROPE".to_string(),
                dispatches: 50,
                total_us: 10_000.0,
                avg_us: 200.0,
                share_pct: 100.0,
                max_gflops: None,
            }],
            by_signature: vec![OpAggregate {
                name: "ROPE f32 m=128 n=1 k=128".to_string(),
                dispatches: 50,
                total_us: 10_000.0,
                avg_us: 200.0,
                share_pct: 100.0,
                max_gflops: None,
            }],
            hints: Vec::new(),
        };

        let report = build_recommendation(
            &gpu,
            "linux",
            "x86_64",
            &manifest,
            Some("llama.cpp"),
            Some(&profile),
            None,
        );
        assert!(report.next_commands.is_empty());
    }

    #[test]
    fn rx9070_q4km_profile_does_not_match_bf16_or_whisper_small_batch() {
        let manifest = load_manifest(None).unwrap();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("results/leaderboard/amd-rx-9070-radv-llama.json");
        let raw = fs::read_to_string(&path).expect("rx9070 leaderboard file should exist");
        let entry: LeaderboardEntry =
            serde_json::from_str(&raw).expect("rx9070 leaderboard should parse");
        let gpu = entry.gpu.expect("rx9070 gpu present");
        let profile = entry.profile.expect("rx9070 profile present");

        // Missing bf16 field in older JSON must deserialize as None, not false.
        assert_eq!(gpu.bf16, None);

        let report_llama = build_recommendation(
            &gpu,
            "linux",
            "x86_64",
            &manifest,
            Some("llama.cpp"),
            Some(&profile),
            None,
        );
        assert!(
            !report_llama
                .applicable_patches
                .iter()
                .any(|p| p.id == "llama-bf16-scalar")
        );

        let report_all =
            build_recommendation(&gpu, "linux", "x86_64", &manifest, None, Some(&profile), None);
        assert!(report_all.next_commands.is_empty());
        let unfiltered = build_recommendation(&gpu, "linux", "x86_64", &manifest, None, None, None);
        assert!(unfiltered.next_commands.is_empty());
        let whisper_batch = report_all
            .applicable_patches
            .iter()
            .find(|p| p.id == "whisper-batch-n-mul-mat-add")
            .unwrap();
        assert_eq!(whisper_batch.matched_profile_share_pct, Some(0.0));
    }

    #[test]
    fn whisper_repo_filter_suggests_whisper_profiling_command() {
        let manifest = load_manifest(None).unwrap();
        let report = build_recommendation(
            &a770(),
            "windows",
            "x86_64",
            &manifest,
            Some("whisper.cpp"),
            None,
            None,
        );
        assert!(
            !report
                .environment_checks
                .iter()
                .any(|c| c.id == "intel-a770-windows-fa0")
        );
        assert!(
            report
                .next_commands
                .iter()
                .any(|c| c.contains("whisper-cli"))
        );
    }

    #[test]
    fn family_only_profile_surfaces_signature_detail_note() {
        let manifest = load_manifest(None).unwrap();
        let profile = ProfileSummary {
            skipped_blocks: None,
            blocks: 1,
            total_gpu_ms: 40.0,
            by_family: vec![OpAggregate {
                name: "MUL_MAT".to_string(),
                dispatches: 100,
                total_us: 40_000.0,
                avg_us: 400.0,
                share_pct: 100.0,
                max_gflops: None,
            }],
            by_signature: Vec::new(),
            hints: Vec::new(),
        };

        let report = build_recommendation(
            &a770(),
            "windows",
            "x86_64",
            &manifest,
            Some("llama.cpp"),
            Some(&profile),
            None,
        );
        let ctx = report.profile_context.expect("profile context present");
        assert!(!ctx.signature_detail);
        assert!(ctx.note.as_deref().is_some_and(|n| n.contains("batch_mode=any")));
    }

    #[test]
    fn whisper_next_commands_use_installed_commit() {
        let mut manifest = load_manifest(None).unwrap();
        for p in &mut manifest.patches {
            if p.repo == "whisper.cpp" {
                p.base_commit = "deadbeef".to_string();
            }
        }
        let report = build_recommendation(
            &a770(),
            "windows",
            "x86_64",
            &manifest,
            Some("whisper.cpp"),
            None,
            None,
        );
        assert!(
            build_next_commands(
                &a770(),
                "windows",
                Some("whisper.cpp"),
                None,
                &report.applicable_patches,
                Some("1234567"),
                None,
            )
            .iter()
            .any(|c| c.contains("(1234567)"))
        );
    }
}
