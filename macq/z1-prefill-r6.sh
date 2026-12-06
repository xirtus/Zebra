# macq: name=z1-prefill-r6
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-3s1cih
# macq: results=docs/macq/z1-prefill-r6
# macq: min_free_gib=6
# macq: timeout_min=60
# macq: thread=Close Zebra's long-prompt gap (Z1)
#
# Round 6 of Z1 (diagnostic, ~10 min): attention kernels alone (examples/prefill_att:
# tile, tile64, nax and three nax variants, with register-pressure proxy), then the
# 4k/14k scorecard again on (hopefully) a quiet machine.
set -uo pipefail
BR=claude/project-thread-3s1cih
WT="$HOME/Projects/Sex/sexwork/z1-prefill"
OUT="$MACQ_OUT"
note() { echo "$*" | tee -a "$OUT/RESULTS.md"; }

note "# Z1 round 6 ($(date -u +%FT%TZ))"
git fetch -q origin "$BR" || { note "FAILED: git fetch"; exit 1; }
SHA=$(git rev-parse FETCH_HEAD)
if [ -d "$WT" ]; then git -C "$WT" checkout -q --detach "$SHA" || exit 1; else git worktree add -q --detach "$WT" "$SHA" || exit 1; fi
cd "$WT"
note "commit: $(git rev-parse --short HEAD); swap: $(sysctl -n vm.swapusage)"
cargo build --release --locked 2>&1 | tail -5 || { note "FAILED: cargo build"; exit 1; }
cargo build --release --locked -p zebra-metal --example prefill_gemm --example prefill_att 2>&1 | tail -3
./target/release/examples/prefill_gemm 512 > "$OUT/gemm.txt" 2>&1
if grep -q "did not compile\|error" "$OUT/gemm.txt"; then note "FAILED: kernels did not compile"; cat "$OUT/gemm.txt" >> "$OUT/RESULTS.md"; exit 1; fi

note ""
note "## Attention kernels alone (512 queries, 24/8 heads, width 128, one layer)"
note '```'
./target/release/examples/prefill_att >> "$OUT/RESULTS.md" 2>&1
note '```'

note ""
note "## Metal tests"
( ZEBRA_METAL_REQUIRED=1 ZEBRA_METAL4_REQUIRED=1 cargo test --release --locked -p zebra-metal --test metal -- --nocapture 2>&1 | grep -E "skipped|panicked|^test |test result" | tail -40 ) > "$OUT/tests.txt"
note "- $(grep -E '^test result' "$OUT/tests.txt" | tail -1)"

MLXDIR=$(ls -d "$HOME"/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/*/ 2>/dev/null | head -1)
MLXBIN="$HOME/Projects/Sex/sexwork/zebra-lora-venv/bin"
[ -x "$MLXBIN/mlx_lm.generate" ] || MLXBIN=/tmp/z1-venv/bin
GGUF=/tmp/z1-llama32-3b.gguf
[ -f "$GGUF" ] || ./target/release/zebra import "$MLXDIR" "$GGUF" 2>&1 | tail -2
note ""
note "## Scorecard 4k / 14k (swap now: $(sysctl -n vm.swapusage))"
python3 scripts/scorecard/scorecard.py --zebra target/release/zebra --mlx-bin "$MLXBIN" \
  --model llama32-3b "$GGUF" "$MLXDIR" --out "$OUT/scorecard" \
  --only run-story-4000-greedy --only run-story-14000-greedy --min-free-gib 4 > "$OUT/scorecard.log" 2>&1
sed -n '/^| Cell/,$p' "$OUT/scorecard/RESULTS.md" | head -12 >> "$OUT/RESULTS.md"
note ""
note "done $(date -u +%FT%TZ)"
