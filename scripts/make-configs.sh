#!/bin/bash
# make-configs.sh — render configs/*.json.in into $STRATA_QWEN4_ROOT/work/ with your real paths.
# Usage: STRATA_QWEN4_ROOT=~/Strata-Qwen4 CUDA_HOME=/opt/cuda scripts/make-configs.sh
set -eu
ROOT=${STRATA_QWEN4_ROOT:-$HOME/Strata-Qwen4}
CUDA=${CUDA_HOME:-/opt/cuda}
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/work"
for t in "$HERE"/configs/*.json.in; do
  out="$ROOT/work/$(basename "${t%.in}")"
  sed -e "s|@ROOT@|$ROOT|g" -e "s|@CUDA@|$CUDA|g" "$t" > "$out"
  echo "wrote $out"
done
