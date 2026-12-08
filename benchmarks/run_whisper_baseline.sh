#!/usr/bin/env bash
set -euo pipefail

# Reproducible Phase 0 stock whisper.cpp Vulkan baseline + per-shader profiler.
# Usage: ./benchmarks/run_whisper_baseline.sh [model_path] [audio_path]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WHISPER_BIN="$ROOT_DIR/build/whisper.cpp/build/bin"
MODEL="${1:-$ROOT_DIR/models/ggml-large-v3-turbo-q5_0.bin}"
AUDIO="${2:-$ROOT_DIR/build/whisper.cpp/samples/jfk.wav}"
THREADS="${WHISPER_THREADS:-8}"
OUT_DIR="$ROOT_DIR/runs"

mkdir -p "$OUT_DIR"

echo "=== Environment ==="
"$ROOT_DIR/benchmarks/capture_env.sh"
echo "whisper_cpp_sha: $(git -C "$ROOT_DIR/build/whisper.cpp" rev-parse --short HEAD)"
echo "model: $(basename "$MODEL")"
echo "audio: $(basename "$AUDIO")"
echo ""

echo "=== whisper-bench ==="
"$WHISPER_BIN/whisper-bench" -m "$MODEL" -t "$THREADS"
echo ""

LOG_FILE="$OUT_DIR/perf_$(basename "$MODEL" .bin).log"
echo "=== GGML_VK_PERF_LOGGER (whisper-cli) ==="
GGML_VK_PERF_LOGGER=1 "$WHISPER_BIN/whisper-cli" -m "$MODEL" -f "$AUDIO" -t "$THREADS" > "$LOG_FILE" 2>&1

python3 - "$LOG_FILE" <<'PY'
import collections, re, sys

path = sys.argv[1]
by_op = collections.defaultdict(float)
by_detail = collections.defaultdict(float)
counts = collections.defaultdict(int)

with open(path) as f:
    for line in f:
        m = re.match(r"^([A-Z0-9_]+)(.*?): (\d+) x ([0-9.]+) us = ([0-9.]+) us", line.strip())
        if not m:
            continue
        op, detail, cnt, _, tot = m.group(1), m.group(2).strip(), int(m.group(3)), float(m.group(4)), float(m.group(5))
        by_op[op] += tot
        key = f"{op} {detail}".strip()
        by_detail[key] += tot
        counts[key] += cnt

total_us = sum(by_op.values())
print(f"Total GPU shader time: {total_us/1000:.2f} ms\n")
print("Top op categories:")
for op, us in sorted(by_op.items(), key=lambda x: -x[1])[:10]:
    print(f"  {op:20s} {us/1000:8.2f} ms ({100*us/total_us:5.1f}%)")
print("\nTop specific dispatches:")
for k, us in sorted(by_detail.items(), key=lambda x: -x[1])[:10]:
    print(f"  {us/1000:8.2f} ms ({100*us/total_us:5.1f}%) | {counts[k]:5d}x | {k}")
PY
