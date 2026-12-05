# macq: name=z4-mixed-bit-qwen3
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-26ys4v
# macq: results=docs/macq/z4-mixed-bit-qwen3
# macq: min_free_gib=5
# macq: timeout_min=60
# macq: swap_storm_gib=6
# macq: thread=Run Fnords mixed-bit models in Zebra (Z4)
#
# Z4 on real weights: `zebra import` on mixed-bit Qwen3-0.6B folders, text against mlx_lm.
# 1. builds branch claude/project-thread-26ys4v in its own worktree (the checkout is untouched);
# 2. runs the import tests on this Mac (NEON);
# 3. finds Fnords' mixed-bit Qwen 3 outputs under ~/Projects/soma (newest two), and also
#    makes one mixed-bit folder from the cached float Qwen/Qwen3-0.6B (no download);
# 4. for each: zebra import, then 4 prompts x 200 greedy tokens with mlx_lm (native dtype
#    and float32 arithmetic) and Zebra (CPU, GPU, default flags). One model process at a time.
set -uo pipefail
BR=claude/project-thread-26ys4v
WT="$HOME/Projects/Sex/sexwork/z4-mixed-bit"
OUT="$MACQ_OUT"
export HF_HUB_OFFLINE=1
note() { echo "$*" | tee -a "$OUT/RESULTS.md"; }

note "# Z4: mixed-bit Qwen 3 in Zebra against mlx_lm ($(date -u +%FT%TZ))"
git fetch -q origin "$BR" || { note "FAILED: git fetch"; exit 1; }
if [ -d "$WT" ]; then git -C "$WT" checkout -q --detach FETCH_HEAD || exit 1; else git worktree add -q --detach "$WT" FETCH_HEAD || exit 1; fi
cd "$WT"
note "commit: $(git rev-parse --short HEAD)"
note "machine: $(sysctl -n machdep.cpu.brand_string), $(sw_vers -productVersion), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
cargo build --release --locked 2>&1 | tail -3
[ -x target/release/zebra ] || { note "FAILED: cargo build"; exit 1; }

note ""
note "## Import tests on this Mac"
cargo test --release --locked -p zebra-cli --test import > "$OUT/tests-import.txt" 2>&1
note "- $(grep -E '^test result' "$OUT/tests-import.txt" | tail -1)"

# A Python with mlx-lm: Fnords' venv, else the LoRA one, else a throwaway.
PY=""
for b in "$HOME/Projects/soma/soma-repo/.venv-fnords/bin" "$HOME/Projects/Sex/sexwork/zebra-lora-venv/bin" /tmp/scorecard-venv/bin /tmp/z4-venv/bin; do
  [ -x "$b/python" ] && "$b/python" -c 'import mlx_lm' 2>/dev/null && { PY="$b/python"; break; }
done
if [ -z "$PY" ]; then
  python3 -m venv /tmp/z4-venv && /tmp/z4-venv/bin/pip -q install mlx-lm==0.32.2 && PY=/tmp/z4-venv/bin/python
fi
[ -n "$PY" ] || { note "FAILED: no Python with mlx-lm"; exit 1; }
note ""
note "python: $PY ($("$PY" -c 'import mlx.core as m, mlx_lm; print("mlx", m.__version__, "mlx-lm", mlx_lm.__version__)' 2>&1 | tail -1))"

FOLDERS=()
while IFS= read -r f; do FOLDERS+=("$f"); done < <("$PY" macq/z4_compare.py find | head -2)
note "Fnords mixed-bit Qwen 3 folders found: ${#FOLDERS[@]}"

SNAP=$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/*/ 2>/dev/null | head -1)
MADE=/tmp/z4-qwen3-0.6b-mixed
if [ -n "$SNAP" ]; then
  rm -rf "$MADE"
  if "$PY" macq/z4_compare.py make "$SNAP" "$MADE" > "$OUT/make.txt" 2>&1; then FOLDERS+=("$MADE"); else note "making a mixed-bit folder from $SNAP failed (see make.txt)"; fi
else
  note "no float Qwen/Qwen3-0.6B in the HF cache, so no folder made here"
fi
[ "${#FOLDERS[@]}" -gt 0 ] || { note "FAILED: no mixed-bit Qwen 3 folder to test"; exit 1; }

FAIL=0
i=0
for F in "${FOLDERS[@]}"; do
  i=$((i + 1))
  note ""
  note "## Model $i: \`$F\`"
  note "size: $(du -sh "$F" | cut -f1)"
  GGUF="/tmp/z4-model-$i.gguf"
  if ! ./target/release/zebra import "$F" "$GGUF" > "$OUT/import-$i.txt" 2>&1; then
    note "FAILED: zebra import"; note '```'; tail -5 "$OUT/import-$i.txt" >> "$OUT/RESULTS.md"; note '```'
    FAIL=1; continue
  fi
  note '```'; cat "$OUT/import-$i.txt" >> "$OUT/RESULTS.md"; note '```'
  mkdir -p "$OUT/model-$i"
  if "$PY" macq/z4_compare.py run "$F" "$GGUF" "$PWD/target/release/zebra" "$OUT/model-$i" > "$OUT/model-$i/table.md" 2> "$OUT/model-$i/stderr.txt"; then
    cat "$OUT/model-$i/table.md" >> "$OUT/RESULTS.md"
  else
    note "FAILED: comparison (see model-$i/stderr.txt)"; note '```'; tail -8 "$OUT/model-$i/stderr.txt" >> "$OUT/RESULTS.md"; note '```'
    FAIL=1
  fi
  rm -f "$GGUF"
  sleep 3
done
rm -rf "$MADE"
exit $FAIL
