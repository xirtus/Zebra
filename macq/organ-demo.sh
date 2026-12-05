#!/usr/bin/env bash
# macq: name=zebra-organ-demo
# macq: repo=~/Projects/Sex/sexwork/zebra-serve
# macq: branch=claude/project-thread-pquy0v
# macq: results=docs/organs
# macq: min_free_gib=5
# macq: timeout_min=90
# Llama 3.2 3B alone vs Llama + struct-layout EGM organ (PR 27). Builds the PR head in
# its own worktree, serves on the GPU with the organ, runs scripts/egm/organ_demo.py.
set -euo pipefail
MODEL="$HOME/Projects/Sex/models/llama32-3b-mlx4.gguf"
PORT=8091
git fetch origin claude/project-thread-pquy0v
WT="$(mktemp -d)/zebra-organ"
git worktree add --detach "$WT" FETCH_HEAD
SERVER=""
REPO="$PWD"
trap 'cd "$REPO"; [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null; git worktree remove --force "$WT" 2>/dev/null || true' EXIT
cd "$WT"
git rev-parse HEAD > "$MACQ_OUT/commit.txt"
cargo build --release -p zebra-cli
./target/release/zebra serve "$MODEL" --port $PORT --no-cache \
  --organ struct_layout=assets/organs/struct_layout.gguf > "$MACQ_OUT/serve.log" 2>&1 &
SERVER=$!
for _ in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/v1/organs" > "$MACQ_OUT/organs.json"
python3 scripts/egm/organ_demo.py --url "http://127.0.0.1:$PORT" --n 60 \
  --out "$MACQ_OUT/llama32_3b_named.json" | tee "$MACQ_OUT/llama32_3b_named.md"
python3 scripts/egm/organ_demo.py --url "http://127.0.0.1:$PORT" --n 30 --plain-names \
  --out "$MACQ_OUT/llama32_3b_plain.json" | tee "$MACQ_OUT/llama32_3b_plain.md"
