#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-only
# Builds kernels/vulkan/*.comp to SPIR-V next to each source (glslang 15.1.0, Ubuntu
# 24.04's glslang-tools, no optimizer). `--check` rebuilds into a temp dir and fails if
# any committed .spv differs.
set -eu
cd "$(dirname "$0")/../kernels/vulkan"
out=.
if [ "${1:-}" = "--check" ]; then out=$(mktemp -d); fi
for f in *.comp; do
  glslangValidator -V --target-env vulkan1.3 -o "$out/${f%.comp}.spv" "$f" >/dev/null
done
if [ "$out" != . ]; then
  for f in *.comp; do
    cmp -s "$out/${f%.comp}.spv" "${f%.comp}.spv" || { echo "stale: ${f%.comp}.spv (run scripts/build_kernels.sh)"; exit 1; }
  done
  echo "SPIR-V up to date"
fi
