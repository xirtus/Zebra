#!/usr/bin/env bash
# macq: name=zebra-z2-moe-granite
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-eu85gt
# macq: results=docs/macq/z2-moe-granite
# macq: min_free_gib=4
# macq: timeout_min=60
# macq: swap_storm_gib=2
# Z2 (PR 34): prompt tok/s of Granite 3.1 1B-A400M (Q4_K_M GGUF, ~0.8 GB) with MoE
# experts grouped by expert vs the old token-by-token path, at 512 and 4096 tokens,
# on the M5 GPU and CPU. Downloads the GGUF once into ~/Projects/Sex/models.
set -euo pipefail
MODEL="$HOME/Projects/Sex/models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf"
if [ ! -f "$MODEL" ]; then
  curl -fL --retry 3 -o "$MODEL.part" \
    https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/main/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf
  mv "$MODEL.part" "$MODEL"
fi
git fetch origin claude/project-thread-eu85gt
WT="$(mktemp -d)/zebra-z2"
git worktree add --detach "$WT" FETCH_HEAD
REPO="$PWD"
trap 'cd "$REPO"; git worktree remove --force "$WT" 2>/dev/null || true' EXIT
cd "$WT"
git rev-parse HEAD > "$MACQ_OUT/commit.txt"
cargo build --release -p zebra-cli
B=./target/release/zebra
{
  echo "# Z2: Granite 3.1 1B-A400M Q4_K_M prompt speed, grouped vs per-token experts"
  echo
  echo "commit $(cat "$MACQ_OUT/commit.txt"), $(sysctl -n machdep.cpu.brand_string)"
  echo
  echo "## GPU (Metal)"
  echo '```'
  /usr/bin/time -l $B moe-bench "$MODEL" --tokens 512,4096 --reps 3 2>"$MACQ_OUT/gpu.stderr"
  echo '```'
  grep -E "maximum resident" "$MACQ_OUT/gpu.stderr" || true
  echo
  echo "## CPU"
  echo '```'
  /usr/bin/time -l $B moe-bench "$MODEL" --tokens 512,4096 --reps 2 --cpu 2>"$MACQ_OUT/cpu.stderr"
  echo '```'
  grep -E "maximum resident" "$MACQ_OUT/cpu.stderr" || true
  echo
  echo "## Text check (GPU, greedy)"
  echo '```'
  $B run "$MODEL" -p "The capital of France is" -n 24 --temp 0 --no-cache 2>&1 | tail -4
  echo '```'
} | tee "$MACQ_OUT/RESULTS.md"
