#!/usr/bin/env bash
# Regenerates golden fixtures for every step (or the steps named as args, e.g. `00-toolchain`).
set -euo pipefail
cd "$(dirname "$0")/.."

steps=("$@")
if [ ${#steps[@]} -eq 0 ]; then
    for d in steps/*/; do steps+=("$(basename "$d")"); done
fi

for s in "${steps[@]}"; do
    gen="steps/$s/gen_fixtures.py"
    [ -f "$gen" ] || continue
    uv run -q "$gen"
done
