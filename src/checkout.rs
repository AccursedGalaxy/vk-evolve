//! Read-only checks against the user's working tree, including local edits.
use serde::Serialize;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Compatibility {
    Unchecked,
    Applies,
    AlreadyApplied,
    Incompatible,
    Unavailable,
}

impl Compatibility {
    pub fn label(self) -> &'static str {
        match self {
            Self::Unchecked => "source unchecked",
            Self::Applies => "applies cleanly",
            Self::AlreadyApplied => "reverse check passed, likely already applied",
            Self::Incompatible => "does not apply",
            Self::Unavailable => "patch unavailable",
        }
    }
}

// Keep checks independent of the working directory and network after installation.
pub fn embedded(path: &str) -> Option<&'static [u8]> {
    macro_rules! files {
        ($($file:literal),+ $(,)?) => {
            match path {
                $($file => Some(include_bytes!(concat!("../", $file)))),+,
                _ => None,
            }
        };
    }
    files!(
        "results/llama-flash-attn-rdna2.patch",
        "results/llama-prefill-rdna2.patch",
        "results/llama-moe-rdna2.patch",
        "results/llama-tg128-rdna2.patch",
        "results/llama-bf16-scalar.patch",
        "results/llama-rdna3-q6k-loop-prefetch.patch",
        "results/llama-rdna3-q6k-full-bm128.patch",
        "results/llama-flash-attn-a770.patch",
        "results/whisper-decoder-graph-scale.patch",
        "results/whisper-norm-mul-add.patch",
        "results/whisper-batch-n-mul-mat-add.patch",
        "patches/llama.cpp/2a9fb59/llama-prefill-rdna2.patch",
        "patches/llama.cpp/2a9fb59/llama-moe-rdna2.patch",
        "patches/llama.cpp/2a9fb59/llama-tg128-rdna2.patch",
        "patches/llama.cpp/2a9fb59/llama-bf16-scalar.patch",
        "patches/llama.cpp/2a9fb59/llama-q6k-scale-prefetch.patch",
        "patches/llama.cpp/2a9fb59/llama-rdna3-q6k-loop-prefetch.patch",
        "patches/llama.cpp/2a9fb59/llama-rdna3-q6k-full-bm128.patch",
        "patches/llama.cpp/2a9fb59/llama-flash-attn-a770.patch",
    )
}

fn git(root: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(root)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env("GIT_OPTIONAL_LOCKS", "0");
    cmd
}

pub fn revision(root: &Path) -> Result<String, String> {
    let out = git(root)
        .args([
            "rev-parse",
            "--is-inside-work-tree",
            "--show-prefix",
            "HEAD",
        ])
        .output()
        .map_err(|e| format!("Cannot run Git for {}: {e}", root.display()))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut lines = text.lines();
    if out.status.success()
        && lines.next() == Some("true")
        && lines.next() == Some("")
        && let Some(head) = lines.next()
        && head.len() >= 40
        && head.bytes().all(|c| c.is_ascii_hexdigit())
    {
        return Ok(head.to_owned());
    }
    Err(format!(
        "Expected the root of a Git checkout with a commit at {}",
        root.display()
    ))
}

fn applies(root: &Path, patch: &[u8], reverse: bool) -> Result<bool, String> {
    let mut cmd = git(root);
    cmd.args(["apply", "--check", "--whitespace=nowarn"]);
    if reverse {
        cmd.arg("--reverse");
    }
    let mut child = cmd
        .arg("-")
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Cannot run git apply: {e}"))?;
    let written = child.stdin.take().unwrap().write_all(patch);
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    match out.status.code() {
        Some(0) => written.map(|_| true).map_err(|e| e.to_string()),
        Some(1) => Ok(false),
        _ => Err(format!(
            "Git could not check the patch: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        )),
    }
}

pub fn check(root: &Path, path: &str, manifest: Option<&Path>) -> Result<Compatibility, String> {
    let content;
    let patch = if let Some(file) = manifest {
        let parent = file.parent().unwrap_or(Path::new("."));
        let base = if parent.ends_with("patches") {
            parent.parent().unwrap_or(parent)
        } else {
            parent
        };
        if !path.ends_with(".patch")
            || !Path::new(path)
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
        {
            return Ok(Compatibility::Unavailable);
        }
        let Ok(bytes) = std::fs::read(base.join(path)) else {
            return Ok(Compatibility::Unavailable);
        };
        content = bytes;
        content.as_slice()
    } else {
        let Some(bytes) = embedded(path) else {
            return Ok(Compatibility::Unavailable);
        };
        bytes
    };
    if applies(root, patch, false)? {
        Ok(Compatibility::Applies)
    } else if applies(root, patch, true)? {
        Ok(Compatibility::AlreadyApplied)
    } else {
        Ok(Compatibility::Incompatible)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn checks_working_files_without_applying_or_switching() {
        let dir = std::env::temp_dir().join(format!("vk checkout {}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let file = dir.join("shader");
        let manifest = dir.join("manifest.json");
        fs::write(
            dir.join("change.patch"),
            "diff --git a/shader b/shader\n--- a/shader\n+++ b/shader\n@@ -1 +1 @@\n-old\n+new\n",
        )
        .unwrap();
        assert!(revision(&dir).is_err());
        assert!(git(&dir).args(["init", "-q"]).status().unwrap().success());
        for (contents, expected) in [
            ("old\n", Compatibility::Applies),
            ("new\n", Compatibility::AlreadyApplied),
            ("edited\n", Compatibility::Incompatible),
        ] {
            fs::write(&file, contents).unwrap();
            assert_eq!(
                check(&dir, "change.patch", Some(&manifest)).unwrap(),
                expected
            );
            assert_eq!(fs::read_to_string(&file).unwrap(), contents);
        }
        assert_eq!(
            check(&dir, "missing.patch", Some(&manifest)).unwrap(),
            Compatibility::Unavailable
        );
        assert_eq!(
            check(&dir, "../change.patch", Some(&manifest)).unwrap(),
            Compatibility::Unavailable
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
