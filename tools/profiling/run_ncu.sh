#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET="$ROOT/tools/profiling/ncu_profile_target.py"
OUTPUT="$ROOT/tools/output/ncu_results.ncu-rep"

mkdir -p "$ROOT/tools/output"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

ncu --set full --force-overwrite --export "$OUTPUT" python "$TARGET"

echo "Profiling results saved to: $OUTPUT"
echo "View in GUI: ncu-ui \"$OUTPUT\""
echo "View in terminal: ncu --import \"$OUTPUT\""
