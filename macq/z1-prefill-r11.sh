# macq: name=z1-prefill-r11
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-3s1cih
# macq: results=docs/macq/z1-prefill-r11
# macq: min_free_gib=5
# macq: timeout_min=75
# macq: thread=Close Zebra's long-prompt gap (Z1)
#
# Round 11 of Z1 (~20 min). Round 10: 0.96 at 4k, 0.90 at 14k; the gap grows with
# context, so attention. New: attend_naxg (ZEBRA_METAL_ATT=naxg) runs one thread group
# per key head with 4 SIMD groups for each of its query heads, so every staged key and
# value block is read once instead of 3 times (24 heads on 8). Kernels alone, tests,
# same text, pass timelines at ~14k and the 4k/14k scorecard, naxg vs naxs.
set -uo pipefail
BR=claude/project-thread-3s1cih
WT="$HOME/Projects/Sex/sexwork/z1-prefill"
OUT="$MACQ_OUT"
note() { echo "$*" | tee -a "$OUT/RESULTS.md"; }

note "# Z1 round 11 ($(date -u +%FT%TZ))"
git fetch -q origin "$BR" || { note "FAILED: git fetch"; exit 1; }
SHA=$(git rev-parse FETCH_HEAD)
if [ -d "$WT" ]; then git -C "$WT" checkout -q --detach "$SHA" || exit 1; else git worktree add -q --detach "$WT" "$SHA" || exit 1; fi
cd "$WT"
note "commit: $(git rev-parse --short HEAD); swap: $(sysctl -n vm.swapusage)"
cargo build --release --locked 2>&1 | tail -5 || { note "FAILED: cargo build"; exit 1; }
cargo build --release --locked -p zebra-metal --example prefill_gemm --example prefill_att 2>&1 | tail -3
./target/release/examples/prefill_gemm 512 > "$OUT/gemm.txt" 2>&1
if grep -q "did not compile\|error\|prefill.metal" "$OUT/gemm.txt"; then note "FAILED: kernels did not compile"; cat "$OUT/gemm.txt" >> "$OUT/RESULTS.md"; exit 1; fi

note ""
note "## Attention kernels alone (512 queries, 24/8 heads, width 128, one layer)"
note '```'
./target/release/examples/prefill_att >> "$OUT/RESULTS.md" 2>&1
note '```'

note ""
note "## Metal tests"
for at in naxs naxg; do
  ( ZEBRA_METAL_ATT=$at ZEBRA_METAL_REQUIRED=1 ZEBRA_METAL4_REQUIRED=1 cargo test --release --locked -p zebra-metal --test metal -- --nocapture 2>&1 | grep -E "skipped|panicked|^test |test result" | tail -40 ) > "$OUT/tests-$at.txt"
  note "- $at: $(grep -E '^test result' "$OUT/tests-$at.txt" | tail -1)"
done

MLXDIR=$(ls -d "$HOME"/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/*/ 2>/dev/null | head -1)
MLXBIN="$HOME/Projects/Sex/sexwork/zebra-lora-venv/bin"
[ -x "$MLXBIN/mlx_lm.generate" ] || MLXBIN=/tmp/z1-venv/bin
GGUF=/tmp/z1-llama32-3b.gguf
[ -f "$GGUF" ] || ./target/release/zebra import "$MLXDIR" "$GGUF" 2>&1 | tail -2
note ""
note "## Same text: greedy 48 tokens, naxs vs naxg"
for len in 4000 14000; do
  python3 -c "import sys; sys.path.insert(0,'scripts/scorecard'); import scorecard; print(scorecard.build_prompt('story', $len, 1.3))" > "/tmp/z1-prompt-$len.txt"
  for at in naxs naxg; do
    ZEBRA_METAL_ATT=$at ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-$len.txt)" -n 48 --temp 0 -c 16384 --draft 0 > "$OUT/text-$len-$at.txt" 2>/dev/null
  done
  cmp -s "$OUT/text-$len-naxs.txt" "$OUT/text-$len-naxg.txt" && note "- ~$len: same text" || { note "- ~$len: texts differ"; note '```'; tail -c 300 "$OUT/text-$len-naxs.txt" >> "$OUT/RESULTS.md"; note ""; note "--- naxg:"; tail -c 300 "$OUT/text-$len-naxg.txt" >> "$OUT/RESULTS.md"; note '```'; }
done
note ""
note "## Pass timelines at ~14k (ZEBRA_PASS_LOG=1)"
for at in naxg naxs; do
  note ""; note "### $at"; note '```'
  ZEBRA_METAL_ATT=$at ZEBRA_PASS_LOG=1 ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-14000.txt)" -n 1 --temp 0 -c 16384 2>&1 | grep -E "\] pass at|prompt .* tokens in" >> "$OUT/RESULTS.md"
  note '```'
done

note ""
note "## Scorecard 4k / 14k (swap now: $(sysctl -n vm.swapusage))"
for at in naxg naxs; do
  ZEBRA_METAL_ATT=$at python3 scripts/scorecard/scorecard.py --zebra target/release/zebra --mlx-bin "$MLXBIN" \
    --model llama32-3b "$GGUF" "$MLXDIR" --out "$OUT/scorecard-$at" \
    --only run-story-4000-greedy --only run-story-14000-greedy --min-free-gib 4 > "$OUT/scorecard-$at.log" 2>&1
  note ""; note "### $at"
  sed -n '/^| Cell/,$p' "$OUT/scorecard-$at/RESULTS.md" | head -12 >> "$OUT/RESULTS.md"
done
note ""
rm -f /tmp/z1-prompt-*.txt
note "done $(date -u +%FT%TZ)"
