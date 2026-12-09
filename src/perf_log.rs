use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpAggregate {
    pub name: String,
    pub dispatches: u64,
    pub total_us: f64,
    pub avg_us: f64,
    pub share_pct: f64,
    pub max_gflops: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub blocks: usize,
    pub total_gpu_ms: f64,
    pub by_family: Vec<OpAggregate>,
    pub by_signature: Vec<OpAggregate>,
    pub hints: Vec<String>,
}

#[derive(Default)]
struct Acc {
    dispatches: u64,
    total_us: f64,
    max_gflops: Option<f64>,
}

/// Parse `GGML_VK_PERF_LOGGER=1` output into aggregated op families and exact op+shape signatures.
pub fn parse_perf_log(input: &str) -> ProfileSummary {
    let mut in_block = false;
    let mut blocks = 0usize;
    let mut family_map: HashMap<String, Acc> = HashMap::new();
    let mut sig_map: HashMap<String, Acc> = HashMap::new();
    let mut total_us_sum = 0.0_f64;

    for raw_line in input.lines() {
        let line = raw_line.trim();
        if line == "Vulkan Timings:" {
            in_block = true;
            blocks += 1;
            continue;
        }
        if !in_block {
            continue;
        }
        if line.starts_with("Total time:") || line.starts_with("----") || line.is_empty() {
            in_block = false;
            continue;
        }

        if let Some((sig, count, total_us, gflops)) = parse_timing_line(line) {
            total_us_sum += total_us;

            let sig_acc = sig_map.entry(sig.clone()).or_default();
            sig_acc.dispatches += count;
            sig_acc.total_us += total_us;
            if let Some(g) = gflops {
                sig_acc.max_gflops = Some(sig_acc.max_gflops.map_or(g, |cur| cur.max(g)));
            }

            let fam = op_family(&sig);
            let fam_acc = family_map.entry(fam).or_default();
            fam_acc.dispatches += count;
            fam_acc.total_us += total_us;
            if let Some(g) = gflops {
                fam_acc.max_gflops = Some(fam_acc.max_gflops.map_or(g, |cur| cur.max(g)));
            }
        }
    }

    let by_family = finalize_map(family_map, total_us_sum);
    let by_signature = finalize_map(sig_map, total_us_sum);
    let hints = build_hints(&by_family);

    ProfileSummary {
        blocks,
        total_gpu_ms: total_us_sum / 1000.0,
        by_family,
        by_signature,
        hints,
    }
}

fn parse_timing_line(line: &str) -> Option<(String, u64, f64, Option<f64>)> {
    // Format: `<OP_SIGNATURE>: <count> x <avg> us = <total> us [(<GFLOPS> GFLOPS/s)]`
    let (sig_part, rest) = line.split_once(':')?;
    let sig = sig_part.trim();
    if sig.is_empty() {
        return None;
    }

    let (count_str, after_x) = rest.split_once(" x ")?;
    let count: u64 = count_str.trim().parse().ok()?;

    let (_, after_eq) = after_x.split_once('=')?;
    let total_token = after_eq.split_whitespace().next()?;
    let total_us: f64 = total_token.parse().ok()?;

    let gflops = after_eq
        .find('(')
        .and_then(|start| after_eq[start + 1..].split_whitespace().next())
        .and_then(|tok| tok.parse::<f64>().ok());

    Some((sig.to_string(), count, total_us, gflops))
}

fn op_family(sig: &str) -> String {
    sig.split_whitespace().next().unwrap_or(sig).to_string()
}

fn finalize_map(map: HashMap<String, Acc>, total_us_sum: f64) -> Vec<OpAggregate> {
    let mut rows: Vec<OpAggregate> = map
        .into_iter()
        .map(|(name, acc)| {
            let avg_us = if acc.dispatches > 0 {
                acc.total_us / acc.dispatches as f64
            } else {
                0.0
            };
            let share_pct = if total_us_sum > 0.0 {
                (acc.total_us / total_us_sum) * 100.0
            } else {
                0.0
            };
            OpAggregate {
                name,
                dispatches: acc.dispatches,
                total_us: acc.total_us,
                avg_us,
                share_pct,
                max_gflops: acc.max_gflops,
            }
        })
        .collect();

    rows.sort_by(|a, b| {
        b.total_us
            .partial_cmp(&a.total_us)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    rows
}

fn build_hints(by_family: &[OpAggregate]) -> Vec<String> {
    let mut hints = Vec::new();
    for op in by_family {
        if op.name == "FLASH_ATTN_EXT" && op.share_pct >= 12.0 {
            hints.push(format!(
                "FLASH_ATTN_EXT is {:.1}% of GPU time; run `vk-evolve sweep` on flash_attn.comp to test Wave32 and tile parameters.",
                op.share_pct
            ));
        }
        if op.name == "ADD" && op.share_pct >= 8.0 {
            hints.push(format!(
                "Unfused ADD is {:.1}% of GPU time ({} dispatches); check bias and residual fusion in mul_mat_vec and norm.",
                op.share_pct, op.dispatches
            ));
        }
        if op.name == "SCALE" && op.share_pct >= 2.0 {
            hints.push(format!(
                "SCALE is {:.1}% of GPU time; check whether Q/K scaling can be folded into flash_attn_ext.",
                op.share_pct
            ));
        }
    }
    hints
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
----------------
Vulkan Timings:
ADD: 41 x 9.783 us = 401.12 us
FLASH_ATTN_EXT dst(64,20,256,1),  q(64,256,20,1): 4 x 207.07 us = 828.28 us (9494.76 GFLOPS/s)
MUL_MAT q5_0 m=1280 n=256 k=1280: 24 x 84.291 us = 2023 us (9948 GFLOPS/s)
Total time: 3252.40 us.
----------------
Vulkan Timings:
ADD: 1 x 1.68 us = 1.68 us
MUL_MAT q5_0 m=1280 n=256 k=1280: 1 x 100 us = 100 us (10500 GFLOPS/s)
Total time: 101.68 us.
"#;

    #[test]
    fn parses_and_aggregates_blocks() {
        let summary = parse_perf_log(SAMPLE);
        assert_eq!(summary.blocks, 2);
        assert!((summary.total_gpu_ms - 3.35408).abs() < 1e-4);
        assert_eq!(summary.by_family[0].name, "MUL_MAT");
        assert_eq!(summary.by_family[0].dispatches, 25);
        assert_eq!(summary.by_family[0].max_gflops, Some(10500.0));
        assert_eq!(summary.by_family[1].name, "FLASH_ATTN_EXT");
        assert_eq!(summary.by_family[2].name, "ADD");
        assert_eq!(summary.by_family[2].dispatches, 42);
        assert!(!summary.hints.is_empty());
    }
}
