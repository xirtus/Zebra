#!/usr/bin/env bash
# macq: name=zebra-z2b-moe-tiled
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-eu85gt
# macq: results=docs/macq/z2b-moe-tiled
# macq: min_free_gib=4
# macq: timeout_min=45
# macq: swap_storm_gib=2
# Z2b: Granite 3.1 1B-A400M Q4_K_M prompt tok/s on the M5 GPU, grouped experts on the
# tiled (Metal 4 matrix-unit) expert kernels vs the 4-entry tiles of PR 34
# (ZEBRA_MOE_TILED=0), each against the per-token path, at 512 and 4096 tokens.
# Also runs the Metal test suite (needs the fixtures: python3 with gguf + numpy).
set -euo pipefail
# The worker's python3 lacks gguf: use the Z1 fixtures venv when it is there.
[ -x /tmp/z1-fixtures-venv/bin/python3 ] && export PATH="/tmp/z1-fixtures-venv/bin:$PATH"
MODEL="$HOME/Projects/Sex/models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf"
test -f "$MODEL"
git fetch origin claude/project-thread-eu85gt
WT="$(mktemp -d)/zebra-z2b"
git worktree add --detach "$WT" FETCH_HEAD
REPO="$PWD"
trap 'cd "$REPO"; git worktree remove --force "$WT" 2>/dev/null || true' EXIT
cd "$WT"
git rev-parse HEAD > "$MACQ_OUT/commit.txt"
cargo build --release -p zebra-cli
B=./target/release/zebra
{
  echo "# Z2b: Granite 3.1 1B-A400M Q4_K_M, GPU prompt speed with tiled expert kernels"
  echo
  echo "commit $(cat "$MACQ_OUT/commit.txt"), $(sysctl -n machdep.cpu.brand_string)"
  echo
  echo "## Tiled expert kernels (default)"
  echo '```'
  /usr/bin/time -l $B moe-bench "$MODEL" --tokens 512,4096 --reps 3 2>"$MACQ_OUT/tiled.stderr"
  echo '```'
  grep -E "maximum resident" "$MACQ_OUT/tiled.stderr" || true
  echo
  echo "## 4-entry tiles (PR 34, ZEBRA_MOE_TILED=0)"
  echo '```'
  ZEBRA_MOE_TILED=0 $B moe-bench "$MODEL" --tokens 512,4096 --reps 3 2>/dev/null
  echo '```'
  echo
  echo "## Text check (GPU, greedy, 600-token prompt then 24 tokens)"
  echo '```'
  P="$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog.']*60))") The capital of France is"
  $B run "$MODEL" -p "$P" -n 24 --temp 0 --no-cache 2>&1 | tail -3
  ZEBRA_MOE_PER_TOKEN=1 $B run "$MODEL" -p "$P" -n 24 --temp 0 --no-cache 2>&1 | tail -3
  echo '```'
  echo
  echo "## Metal tests (expert kernels against the CPU)"
  echo '```'
  if python3 -c "import gguf, numpy" 2>/dev/null; then
    python3 scripts/make_fixtures.py >/dev/null 2>&1
    ZEBRA_FIXTURES_REQUIRED=1 cargo test --release -p zebra-metal --test metal grouped_experts 2>&1 | grep -E "test |grouped vs|panicked|differs" || true
  else
    echo "skipped: python3 lacks gguf/numpy"
  fi
  echo '```'
} | tee "$MACQ_OUT/RESULTS.md"
