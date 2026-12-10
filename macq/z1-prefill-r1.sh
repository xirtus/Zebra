# macq: name=z1-prefill-r1
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-3s1cih
# macq: results=docs/macq/z1-prefill-r1
# macq: min_free_gib=6
# macq: timeout_min=150
# macq: thread=Close Zebra's long-prompt gap (Z1)
#
# Round 1 of Z1: Zebra's long-prompt reading against mlx-lm on Llama 3.2 3B MLX 4-bit.
# 1. builds branch claude/project-thread-3s1cih in its own worktree (the checkout is untouched);
# 2. Metal kernel tests, default kernels and the new staged ones (prefill.metal);
# 3. kernel benchmark (examples/prefill_gemm): mppw vs s64 vs s128 at 128/512/2048-token passes;
# 4. per-class GPU profile of a ~4k and ~14k prompt, mppw vs s64;
# 5. scorecard cells run-story-4000-greedy and run-story-14000-greedy for:
#    default (mppw), s64, s128, s64 + 256-token passes, s64 + 512-token passes.
set -uo pipefail
BR=claude/project-thread-3s1cih
WT="$HOME/Projects/Sex/sexwork/z1-prefill"
OUT="$MACQ_OUT"
note() { echo "$*" | tee -a "$OUT/RESULTS.md"; }

note "# Z1 round 1 ($(date -u +%FT%TZ))"
git fetch -q origin "$BR" || { note "FAILED: git fetch"; exit 1; }
SHA=$(git rev-parse FETCH_HEAD)
if [ -d "$WT" ]; then git -C "$WT" checkout -q --detach "$SHA" || exit 1; else git worktree add -q --detach "$WT" "$SHA" || exit 1; fi
cd "$WT"
note "commit: $(git rev-parse --short HEAD)"
note "machine: $(sysctl -n machdep.cpu.brand_string), $(sw_vers -productVersion), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB"
cargo build --release --locked 2>&1 | tail -5 || { note "FAILED: cargo build"; exit 1; }
cargo build --release --locked -p zebra-metal --example prefill_gemm 2>&1 | tail -3


note ""
note "## Metal tests"
( ZEBRA_METAL_REQUIRED=1 ZEBRA_METAL4_REQUIRED=1 cargo test --release --locked -p zebra-metal --test metal 2>&1 | tail -40 ) > "$OUT/tests-default.txt"
( ZEBRA_METAL_GEMM=s64 ZEBRA_METAL_REQUIRED=1 cargo test --release --locked -p zebra-metal --test metal 2>&1 | tail -40 ) > "$OUT/tests-s64.txt"
( ZEBRA_METAL_GEMM=s128 ZEBRA_METAL_REQUIRED=1 cargo test --release --locked -p zebra-metal --test metal 2>&1 | tail -40 ) > "$OUT/tests-s128.txt"
for f in default s64 s128; do note "- $f: $(grep -E '^test result' "$OUT/tests-$f.txt" | tail -1)"; done

note ""
note "## Kernel benchmark (GPU time of one product, Llama 3.2 3B shapes, random MLX 4-bit weights)"
ZEBRA_METAL_GEMM=s64 ZEBRA_BENCH_REPS=9 ./target/release/examples/prefill_gemm 128 512 2048 > "$OUT/gemm.txt" 2>&1
note '```'; cat "$OUT/gemm.txt" >> "$OUT/RESULTS.md"; note '```'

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
note "## GPU profile per kernel class (one prompt pass, -n 1)"
for len in 4000 14000; do
  python3 -c "import sys; sys.path.insert(0,'scripts/scorecard'); import scorecard; print(scorecard.build_prompt('story', $len, 1.3))" > "/tmp/z1-prompt-$len.txt"
  for g in mppw s64; do
    note ""; note "### ~$len tokens, $g"
    note '```'
    ZEBRA_METAL_GEMM=$g ZEBRA_METAL_PROFILE=1 ./target/release/zebra run "$GGUF" -p "$(cat /tmp/z1-prompt-$len.txt)" -n 1 --temp 0 -c 16384 --no-cache 2>&1 | grep -E "zebra\]|tok/s" | tail -14 >> "$OUT/RESULTS.md"
    note '```'
    sleep 3
  done
done

note ""
note "## Scorecard cells (Zebra vs mlx-lm, medians of 3 each)"
for v in "mppw:" "s64:" "s128:" "s64:256" "s64:512"; do
  g=${v%%:*}; b=${v#*:}
  name="$g${b:+-b$b}"
  ( export ZEBRA_METAL_GEMM=$g; [ -n "$b" ] && export ZEBRA_METAL_BATCH=$b
    python3 scripts/scorecard/scorecard.py --zebra target/release/zebra --mlx-bin "$MLXBIN" \
      --model llama32-3b "$GGUF" "$MLXDIR" --out "$OUT/scorecard-$name" \
      --only run-story-4000-greedy --only run-story-14000-greedy --min-free-gib 4 ) > "$OUT/scorecard-$name.log" 2>&1
  note ""; note "### $name"
  sed -n '/^|/p' "$OUT/scorecard-$name/RESULTS.md" 2>/dev/null | head -12 >> "$OUT/RESULTS.md"
done
note ""
note "done $(date -u +%FT%TZ)"
