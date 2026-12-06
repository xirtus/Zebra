# macq: name=z1-prefill-r9
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-3s1cih
# macq: results=docs/macq/z1-prefill-r9
# macq: min_free_gib=5
# macq: timeout_min=75
# macq: thread=Close Zebra's long-prompt gap (Z1)
#
# Round 9 of Z1 (~20 min). Round 8: a 512-token pass costs ~250 ms at position 0 of
# which the products are ~184 ms; the rest is mostly float activations going through
# memory. New: mppsf_a4 does gate and up in one kernel and writes silu(gate)*up as
# halves for the down product (ZEBRA_METAL_FUSE=0 = old path). Also measures the first
# pass's ~300 ms of extra wall time (ZEBRA_RESERVE=0 = cache grows by doubling) and the
# per-class GPU shares (ZEBRA_METAL_PROFILE=1).
set -uo pipefail
BR=claude/project-thread-3s1cih
WT="$HOME/Projects/Sex/sexwork/z1-prefill"
OUT="$MACQ_OUT"
note() { echo "$*" | tee -a "$OUT/RESULTS.md"; }

note "# Z1 round 9 ($(date -u +%FT%TZ))"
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
note "## Metal tests"
for fu in 1 0; do
  ( ZEBRA_METAL_FUSE=$fu ZEBRA_METAL_REQUIRED=1 ZEBRA_METAL4_REQUIRED=1 cargo test --release --locked -p zebra-metal --test metal -- --nocapture 2>&1 | grep -E "skipped|panicked|^test |test result" | tail -40 ) > "$OUT/tests-fuse$fu.txt"
  note "- fuse=$fu: $(grep -E '^test result' "$OUT/tests-fuse$fu.txt" | tail -1)"
done

MLXDIR=$(ls -d "$HOME"/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/*/ 2>/dev/null | head -1)
MLXBIN="$HOME/Projects/Sex/sexwork/zebra-lora-venv/bin"
[ -x "$MLXBIN/mlx_lm.generate" ] || MLXBIN=/tmp/z1-venv/bin
GGUF=/tmp/z1-llama32-3b.gguf
[ -f "$GGUF" ] || ./target/release/zebra import "$MLXDIR" "$GGUF" 2>&1 | tail -2
note ""
note "## Same text: greedy 48 tokens, fused vs not (should be identical: same arithmetic)"
for len in 4000 14000; do
  python3 -c "import sys; sys.path.insert(0,'scripts/scorecard'); import scorecard; print(scorecard.build_prompt('story', $len, 1.3))" > "/tmp/z1-prompt-$len.txt"
  for fu in 0 1; do
    ZEBRA_METAL_FUSE=$fu ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-$len.txt)" -n 48 --temp 0 -c 16384 --draft 0 > "$OUT/text-$len-fuse$fu.txt" 2>/dev/null
  done
  cmp -s "$OUT/text-$len-fuse0.txt" "$OUT/text-$len-fuse1.txt" && note "- ~$len: same text" || { note "- ~$len: texts differ"; note '```'; tail -c 300 "$OUT/text-$len-fuse0.txt" >> "$OUT/RESULTS.md"; note ""; note "--- fused:"; tail -c 300 "$OUT/text-$len-fuse1.txt" >> "$OUT/RESULTS.md"; note '```'; }
done

note ""
note "## GPU time per kernel class, ~4k prompt (ZEBRA_METAL_PROFILE=1: each class in its own command buffers)"
for fu in 1 0; do
  note ""; note "### fuse=$fu"; note '```'
  ZEBRA_METAL_FUSE=$fu ZEBRA_METAL_PROFILE=1 ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-4000.txt)" -n 1 --temp 0 -c 16384 2>&1 | grep -E "Metal profile|\]   " >> "$OUT/RESULTS.md"
  note '```'
done

note ""
note "## Pass timelines (ZEBRA_PASS_LOG=1)"
for len in 4000 14000; do
  for cfg in "fuse1:ZEBRA_METAL_FUSE=1" "fuse0:ZEBRA_METAL_FUSE=0" "fuse1-noreserve:ZEBRA_RESERVE=0"; do
    name=${cfg%%:*}; envs=${cfg#*:}
    note ""; note "### ~$len $name"; note '```'
    env $envs ZEBRA_PASS_LOG=1 ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-$len.txt)" -n 1 --temp 0 -c 16384 2>&1 | grep -E "\] pass at|prompt .* tokens in" >> "$OUT/RESULTS.md"
    note '```'
  done
done

note ""
note "## Scorecard 4k / 14k"
for fu in 1 0; do
  note ""; note "### fuse=$fu (before: swap $(sysctl -n vm.swapusage); free pages $(vm_stat | awk '/Pages free/ {print $3}'))"
  ZEBRA_METAL_FUSE=$fu python3 scripts/scorecard/scorecard.py --zebra target/release/zebra --mlx-bin "$MLXBIN" \
    --model llama32-3b "$GGUF" "$MLXDIR" --out "$OUT/scorecard-fuse$fu" \
    --only run-story-4000-greedy --only run-story-14000-greedy --min-free-gib 4 > "$OUT/scorecard-fuse$fu.log" 2>&1
  sed -n '/^| Cell/,$p' "$OUT/scorecard-fuse$fu/RESULTS.md" | head -12 >> "$OUT/RESULTS.md"
done
note ""
note "done $(date -u +%FT%TZ)"
