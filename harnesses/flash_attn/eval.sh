#!/usr/bin/env bash
set -euo pipefail

# Compile -> validate -> CPU-ref verify -> GPU timestamp benchmark for flash_attn.comp.
# Usage: ./harnesses/flash_attn/eval.sh [shader.comp] [extra fa_bench args...]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HARNESS_DIR="$ROOT_DIR/harnesses/flash_attn"
SHADER_INC="$ROOT_DIR/build/whisper.cpp/ggml/src/ggml-vulkan/vulkan-shaders"
if [ ! -d "$SHADER_INC" ]; then
  echo "ERROR: Shader include directory not found: $SHADER_INC" >&2
  echo "Clone whisper.cpp into build/whisper.cpp first (git clone https://github.com/ggml-org/whisper.cpp build/whisper.cpp)." >&2
  exit 1
fi
SHADER="${1:-$SHADER_INC/flash_attn.comp}"
if [ $# -gt 0 ]; then shift; fi

BUILD_DIR="$ROOT_DIR/build/harness_fa"
BIN="$BUILD_DIR/fa_bench"
SPV="$BUILD_DIR/candidate.spv"

mkdir -p "$BUILD_DIR"

if [ ! -x "$BIN" ] || [ "$HARNESS_DIR/fa_bench.cpp" -nt "$BIN" ]; then
  g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Wno-missing-field-initializers \
    "$HARNESS_DIR/fa_bench.cpp" -lvulkan -o "$BIN"
fi

# Match ggml-vulkan flash_attn_f32_f16_dot2 compile flags (no -O for dot2).
glslc -fshader-stage=compute --target-env=vulkan1.2 \
  -I "$SHADER_INC" \
  -DFLOAT_TYPE=float16_t \
  -DFLOAT_TYPEV2=f16vec2 \
  -DFLOAT_TYPEV4=f16vec4 \
  -DFLOAT16=1 \
  -DFLOAT_TYPE_MAX="float16_t(65504.0)" \
  -DACC_TYPE=float \
  -DACC_TYPEV2=vec2 \
  -DACC_TYPEV4=vec4 \
  -DDATA_A_IQ4_NL=1 \
  -DQ_TYPE=float \
  -DD_TYPE=float \
  -DD_TYPEV4=vec4 \
  -DDOT2_F16=1 \
  "$SHADER" -o "$SPV"

exec "$BIN" "$SPV" --require-validation --ref-cache-dir "$BUILD_DIR" "$@"
