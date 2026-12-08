#!/usr/bin/env bash
set -euo pipefail

# Prints a compact hardware + Vulkan driver snapshot for benchmark reproducibility.

echo "timestamp: $(date -Iseconds)"
echo "repo_sha: $(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')"
echo "kernel: $(uname -r)"
echo "cpu: $(lscpu | awk -F: '/Model name/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')"
vulkaninfo --summary 2>/dev/null | awk '
  /deviceName/ {sub(/.*= /, ""); print "gpu: " $0}
  /driverInfo/ {sub(/.*= /, ""); print "driver: " $0}
  /apiVersion/ && !seen++ {sub(/.*= /, ""); print "vulkan_api: " $0}
'
echo "glslc: $(glslc --version 2>&1 | head -n 1)"
