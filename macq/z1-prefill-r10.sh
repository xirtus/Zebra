# macq: name=z1-prefill-r10
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-3s1cih
# macq: results=docs/macq/z1-prefill-r10
# macq: min_free_gib=5
# macq: timeout_min=75
# macq: thread=Close Zebra's long-prompt gap (Z1)
#
# Round 10 of Z1 (~12 min): `zebra run` now times the prompt after tokenizing, as
# mlx_lm.generate does (it used to tokenize inside the timed part). Pass log at ~4k
# (the first pass's "before" should shrink) and the 4k/14k scorecard.
set -uo pipefail
BR=claude/project-thread-3s1cih
WT="$HOME/Projects/Sex/sexwork/z1-prefill"
OUT="$MACQ_OUT"
note() { echo "$*" | tee -a "$OUT/RESULTS.md"; }

note "# Z1 round 10 ($(date -u +%FT%TZ))"
git fetch -q origin "$BR" || { note "FAILED: git fetch"; exit 1; }
SHA=$(git rev-parse FETCH_HEAD)
if [ -d "$WT" ]; then git -C "$WT" checkout -q --detach "$SHA" || exit 1; else git worktree add -q --detach "$WT" "$SHA" || exit 1; fi
cd "$WT"
note "commit: $(git rev-parse --short HEAD); swap: $(sysctl -n vm.swapusage)"
cargo build --release --locked 2>&1 | tail -5 || { note "FAILED: cargo build"; exit 1; }
cargo build --release --locked -p zebra-metal --example prefill_gemm --example prefill_att 2>&1 | tail -3
./target/release/examples/prefill_gemm 512 > "$OUT/gemm.txt" 2>&1
if grep -q "did not compile\|error\|prefill.metal" "$OUT/gemm.txt"; then note "FAILED: kernels did not compile"; cat "$OUT/gemm.txt" >> "$OUT/RESULTS.md"; exit 1; fi

MLXDIR=$(ls -d "$HOME"/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots/*/ 2>/dev/null | head -1)
MLXBIN="$HOME/Projects/Sex/sexwork/zebra-lora-venv/bin"
[ -x "$MLXBIN/mlx_lm.generate" ] || MLXBIN=/tmp/z1-venv/bin
GGUF=/tmp/z1-llama32-3b.gguf
[ -f "$GGUF" ] || ./target/release/zebra import "$MLXDIR" "$GGUF" 2>&1 | tail -2
for len in 4000 14000; do
  python3 -c "import sys; sys.path.insert(0,'scripts/scorecard'); import scorecard; print(scorecard.build_prompt('story', $len, 1.3))" > "/tmp/z1-prompt-$len.txt"
done
note ""
note "## Pass timeline ~4k (ZEBRA_PASS_LOG=1)"
note '```'
ZEBRA_PASS_LOG=1 ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-4000.txt)" -n 1 --temp 0 -c 16384 2>&1 | grep -E "\] pass at|prompt .* tokens in" >> "$OUT/RESULTS.md"
note '```'
note ""
note "## Scorecard 4k / 14k (before: swap $(sysctl -n vm.swapusage); free pages $(vm_stat | awk '/Pages free/ {print $3}'))"
python3 scripts/scorecard/scorecard.py --zebra target/release/zebra --mlx-bin "$MLXBIN" \
  --model llama32-3b "$GGUF" "$MLXDIR" --out "$OUT/scorecard" \
  --only run-story-4000-greedy --only run-story-14000-greedy --min-free-gib 4 > "$OUT/scorecard.log" 2>&1
sed -n '/^| Cell/,$p' "$OUT/scorecard/RESULTS.md" | head -12 >> "$OUT/RESULTS.md"
rm -f /tmp/z1-prompt-*.txt
note ""
note "done $(date -u +%FT%TZ)"
