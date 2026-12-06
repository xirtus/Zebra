# macq: name=z1-prefill-r4
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-3s1cih
# macq: results=docs/macq/z1-prefill-r4
# macq: min_free_gib=6
# macq: timeout_min=150
# macq: thread=Close Zebra's long-prompt gap (Z1)
#
# Round 4 of Z1: prompt cache room reserved at once (no doubling copies), ZEBRA_PASS_LOG
# timeline, and attend_tile64 (64 queries x 32 keys) against tile (32 x 64) and nax.
set -uo pipefail
BR=claude/project-thread-3s1cih
WT="$HOME/Projects/Sex/sexwork/z1-prefill"
OUT="$MACQ_OUT"
note() { echo "$*" | tee -a "$OUT/RESULTS.md"; }

note "# Z1 round 4 ($(date -u +%FT%TZ))"
git fetch -q origin "$BR" || { note "FAILED: git fetch"; exit 1; }
SHA=$(git rev-parse FETCH_HEAD)
if [ -d "$WT" ]; then git -C "$WT" checkout -q --detach "$SHA" || exit 1; else git worktree add -q --detach "$WT" "$SHA" || exit 1; fi
cd "$WT"
note "commit: $(git rev-parse --short HEAD)"
note "machine: $(sysctl -n machdep.cpu.brand_string), $(sw_vers -productVersion), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
cargo build --release --locked 2>&1 | tail -5 || { note "FAILED: cargo build"; exit 1; }
cargo build --release --locked -p zebra-metal --example prefill_gemm 2>&1 | tail -3
note ""
note "## Kernel check (prefill.metal must compile; 512-token products)"
./target/release/examples/prefill_gemm 512 > "$OUT/gemm.txt" 2>&1
note '```'; cat "$OUT/gemm.txt" >> "$OUT/RESULTS.md"; note '```'
if grep -q "did not compile\|error" "$OUT/gemm.txt"; then note "FAILED: prefill.metal did not compile (see above)"; exit 1; fi


note ""
note "## Metal tests"
FIXV=/tmp/z1-fixtures-venv
if [ ! -f crates/zebra/tests/fixtures/.made ]; then
  { [ -x $FIXV/bin/python ] || { python3 -m venv $FIXV && $FIXV/bin/pip -q install gguf==0.19.0 numpy; }; } && $FIXV/bin/python scripts/make_fixtures.py >/dev/null 2>&1 && touch crates/zebra/tests/fixtures/.made || note "(fixtures could not be made; model tests may skip)"
fi
( ZEBRA_METAL_ATT=tile ZEBRA_METAL_REQUIRED=1 ZEBRA_METAL4_REQUIRED=1 cargo test --release --locked -p zebra-metal --test metal -- --nocapture 2>&1 | grep -E "skipped|panicked|^test |test result" | tail -40 ) > "$OUT/tests-tile.txt"
( ZEBRA_METAL_ATT=nax ZEBRA_METAL_REQUIRED=1 ZEBRA_METAL4_REQUIRED=1 cargo test --release --locked -p zebra-metal --test metal -- --nocapture 2>&1 | grep -E "skipped|panicked|^test |test result" | tail -40 ) > "$OUT/tests-nax.txt"
( ZEBRA_METAL_ATT=tile64 ZEBRA_METAL_REQUIRED=1 cargo test --release --locked -p zebra-metal --test metal -- --nocapture 2>&1 | grep -E "skipped|panicked|^test |test result" | tail -40 ) > "$OUT/tests-tile64.txt"
for f in tile tile64 nax; do note "- $f: $(grep -E '^test result' "$OUT/tests-$f.txt" | tail -1)"; grep -E "skipped|panicked" "$OUT/tests-$f.txt" | head -5 >> "$OUT/RESULTS.md"; done

# Model and mlx-lm
MLXDIR=$(ls -d "$HOME"/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/*/ 2>/dev/null | head -1)
MLXBIN=""
for b in "$HOME/Projects/Sex/sexwork/zebra-lora-venv/bin" /tmp/scorecard-venv/bin; do
  [ -x "$b/mlx_lm.generate" ] && { MLXBIN="$b"; break; }
done
if [ -z "$MLXBIN" ]; then
  python3 -m venv /tmp/z1-venv && /tmp/z1-venv/bin/pip -q install mlx-lm==0.32.2 && MLXBIN=/tmp/z1-venv/bin
fi
note ""
note "mlx: $MLXBIN ($("$MLXBIN/python" -c 'import mlx.core as m, mlx_lm; print("mlx", m.__version__, "mlx-lm", mlx_lm.__version__)' 2>&1 | tail -1)); model: $MLXDIR"
[ -n "$MLXDIR" ] || { note "FAILED: no mlx-community/Llama-3.2-3B-Instruct-4bit in the HF cache"; exit 1; }
GGUF=/tmp/z1-llama32-3b.gguf
[ -f "$GGUF" ] || ./target/release/zebra import "$MLXDIR" "$GGUF" 2>&1 | tail -2

note ""
note "## Same text: greedy 48 tokens, tile vs tile64 vs nax"
for len in 4000 14000; do
  python3 -c "import sys; sys.path.insert(0,'scripts/scorecard'); import scorecard; print(scorecard.build_prompt('story', $len, 1.3))" > "/tmp/z1-prompt-$len.txt"
  for at in tile tile64 nax; do
    ZEBRA_METAL_ATT=$at ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-$len.txt)" -n 48 --temp 0 -c 16384 --draft 0 > "$OUT/text-$len-$at.txt" 2>/dev/null
  done
  cmp -s "$OUT/text-$len-tile.txt" "$OUT/text-$len-tile64.txt" && note "- ~$len: tile64 same text as tile" || note "- ~$len: tile64 text DIFFERS from tile"
  if cmp -s "$OUT/text-$len-tile.txt" "$OUT/text-$len-nax.txt"; then note "- ~$len: nax same text"; else note "- ~$len: texts differ:"; note '```'; tail -c 600 "$OUT/text-$len-tile.txt" >> "$OUT/RESULTS.md"; note ""; note "--- nax:"; tail -c 600 "$OUT/text-$len-nax.txt" >> "$OUT/RESULTS.md"; note '```'; fi
done

note ""
note "## Pass timeline at ~14k (ZEBRA_PASS_LOG=1, default settings, no profiling)"
note '```'
ZEBRA_PASS_LOG=1 ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-14000.txt)" -n 1 --temp 0 -c 16384 2>&1 | grep -E "\] pass at|prompt .* tokens in" >> "$OUT/RESULTS.md"
note '```'

note ""
note "## GPU profile per kernel class (one prompt pass, -n 1)"
for len in 4000 14000; do
  for at in tile tile64 nax; do
    note ""; note "### ~$len tokens, $at"
    note '```'
    ZEBRA_METAL_ATT=$at ZEBRA_METAL_PROFILE=1 ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-$len.txt)" -n 1 --temp 0 -c 16384 2>&1 | grep -E "prompt .* tokens in|Metal profile|^\[zebra\]   " | tail -10 >> "$OUT/RESULTS.md"
    note '```'
    sleep 3
  done
done

note ""
note "## Scorecard cells (Zebra vs mlx-lm, medians of 3 each)"
for v in "tile:512" "tile64:512" "tile:1024"; do
  g=${v%%:*}; b=${v#*:}
  name="$g-b$b"
  ( export ZEBRA_METAL_ATT=$g ZEBRA_METAL_BATCH=$b
    python3 scripts/scorecard/scorecard.py --zebra target/release/zebra --mlx-bin "$MLXBIN" \
      --model llama32-3b "$GGUF" "$MLXDIR" --out "$OUT/scorecard-$name" \
      --only run-story-4000-greedy --only run-story-14000-greedy --min-free-gib 4 ) > "$OUT/scorecard-$name.log" 2>&1
  note ""; note "### $name"
  sed -n '/^|/p' "$OUT/scorecard-$name/RESULTS.md" 2>/dev/null | head -12 >> "$OUT/RESULTS.md"
done
note ""
note "done $(date -u +%FT%TZ)"
