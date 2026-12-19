#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CC_BIN="${CC:-gcc}"

UNAME_S="$(uname -s)"
if [[ "${UNAME_S}" == "Darwin" ]]; then
    OUT_LIB="${SCRIPT_DIR}/libsecdogie_cortex_simd.dylib"
    SHARED_FLAG="-dynamiclib"
else
    OUT_LIB="${SCRIPT_DIR}/libsecdogie_cortex_simd.so"
    SHARED_FLAG="-shared"
fi

# CRITICAL: NEVER use -ffast-math or -ffinite-math-only so IEEE-754 NaN/Inf fail-closed detection stays exact.
"${CC_BIN}" \
    -std=c11 \
    -O3 \
    -march=native \
    -fno-math-errno \
    -fno-trapping-math \
    -fPIC \
    -Wall -Wextra -Werror \
    "${SHARED_FLAG}" \
    "${SCRIPT_DIR}/cortex_simd.c" \
    -lm \
    -o "${OUT_LIB}"

echo "Built ${OUT_LIB} using ${CC_BIN}"
