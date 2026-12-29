#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Scorecard: Zebra against MLX (mlx-lm) on a Mac, over a grid of prompt lengths,
sampling modes and chats at once, to show every cell where Zebra is slower.

Python 3.9+ standard library only. See README.md in this folder.

Safety rules (the Mac has run out of memory before):
- one model process alive at a time: each is waited for, or stopped, before the next;
- free memory (vm_stat: free + inactive + speculative pages) is checked before every
  process; a cell that cannot get it is recorded as "skipped: low memory";
- only processes this script started are ever signalled, each in its own process
  group; a port that is already in use is left alone and the cell fails.
"""

import argparse
import atexit
import fnmatch
import hashlib
import http.client
import json
import os
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

PROMPT_LENGTHS = [50, 150, 300, 600, 2000, 4000, 6000, 14000]
KINDS = ["summary", "story"]
SAMPLINGS = ["greedy", "sampled"]
CHATS = [1, 2, 3, 4]
ENGINES = ["zebra", "mlx"]
FORBIDDEN_PORTS = {7178, 8080, 8157}
SLOWER_BELOW = 0.98  # Zebra is marked slower when it is more than 2% behind.
GIB = 1 << 30

# `zebra run` samples with these unless told otherwise (Params::default in
# crates/zebra/src/session.rs); MLX is given the same so sampled cells do equal work.
ZEBRA_TOP_P, ZEBRA_TOP_K, ZEBRA_MIN_P = 0.95, 40, 0.05


# ---------------------------------------------------------------- prompt text

PEOPLE = ["the miller", "the ferryman", "the schoolmaster", "the baker's daughter", "the old shepherd",
          "the clockmaker", "the widow at the mill", "the young surveyor", "the innkeeper", "the weaver"]
PLACES = ["the river", "the market square", "the north road", "the orchard", "the stone bridge",
          "the harbour", "the chapel hill", "the lower meadow", "the forest edge", "the old quarry"]
TIMES = ["In the early morning", "Before the first frost", "On market day", "After the long rain",
         "Late in the evening", "At the turn of the year", "During the harvest", "When the fog lifted"]
VERBS = ["carried", "mended", "counted", "sold", "found", "painted", "measured", "gathered", "traded", "hid"]
THINGS = ["a basket of apples", "three lanterns", "the broken wheel", "a bundle of letters", "the brass bell",
          "a sack of flour", "two grey horses", "the iron key", "a coil of rope", "the wooden chest"]
REASONS = ["because the winter would be hard", "so that the children could cross safely",
           "although nobody had asked for it", "while the bells were ringing", "as the council had decided",
           "since the road was closed", "before the travellers arrived", "and told no one about it"]


def sentences(seed):
    """An endless, repeatable stream of plain sentences about a made-up village."""
    rng = random.Random(seed)
    while True:
        yield "%s %s %s %s near %s %s." % (
            rng.choice(TIMES), rng.choice(PEOPLE), rng.choice(VERBS), rng.choice(THINGS),
            rng.choice(PLACES), rng.choice(REASONS))


def passage(words, seed):
    """About `words` words of text, in paragraphs of five sentences."""
    out, count, n = [], 0, 0
    for s in sentences(seed):
        if count >= words:
            break
        out.append(s)
        count += len(s.split())
        n += 1
        out.append("\n\n" if n % 5 == 0 else " ")
    return "".join(out).strip()


SUMMARY_HEAD = "Read the village chronicle below.\n\n"
SUMMARY_TAIL = "\n\nSummarise the chronicle above, keeping its own sentences where you can.\n\nSummary:"
STORY_HEAD = "These are notes about a village.\n\n"
STORY_TAIL = ("\n\nNow write an original story about a sea voyage far from this village, with new "
              "characters and events that are not in the notes.\n\nStory:")


def build_prompt(kind, tokens, tokens_per_word, seed=1):
    """A raw-text prompt of about `tokens` tokens. Real counts are in the results."""
    head, tail = (SUMMARY_HEAD, SUMMARY_TAIL) if kind == "summary" else (STORY_HEAD, STORY_TAIL)
    words = int(tokens / tokens_per_word) - len((head + tail).split())
    return head + passage(max(words, 5), seed) + tail


def chat_prompt(index, tokens, tokens_per_word):
    """One chat's user message. Each starts with different words, so no chat can
    reuse another's cached start."""
    opening = ["Listen:", "Consider this:", "Here is a record:", "Note the following:"][index % 4]
    tail = " Write an original story about what happens next in the village."
    words = int(tokens / tokens_per_word) - len((opening + tail).split())
    return opening + " " + passage(max(words, 5), 100 + index) + tail


# ---------------------------------------------------------------- parsing

ZEBRA_RUN_RE = re.compile(
    r"\[zebra\] prompt (\d+) tokens in ([\d.]+)s \(([\d.]+) tok/s\) · generated (\d+) in ([\d.]+)s "
    r"\(([\d.]+) tok/s\)(?: · guesses (\d+)/(\d+) accepted)?")
ZEBRA_CACHED_RE = re.compile(r"\[zebra\] (\d+) of the prompt's \d+ tokens came from the prompt cache")
MLX_PROMPT_RE = re.compile(r"Prompt: (\d+) tokens, ([\d.]+) tokens-per-sec")
MLX_GEN_RE = re.compile(r"Generation: (\d+) tokens, ([\d.]+) tokens-per-sec")
MLX_PEAK_RE = re.compile(r"Peak memory: ([\d.]+) GB")
TIME_FOOTPRINT_RE = re.compile(r"(\d+)\s+peak memory footprint")
TIME_RSS_RE = re.compile(r"(\d+)\s+maximum resident set size")


def last(regex, text):
    """The last match: generated text printed earlier could look like a stats line."""
    found = None
    for found in regex.finditer(text):
        pass
    return found


def first_token_s(tokens, tok_s):
    return round(tokens / tok_s, 4) if tok_s > 0 else None


def parse_zebra_run(text):
    """`zebra run` stats from its last stderr line (crates/zebra-cli/src/lib.rs, run())."""
    m = last(ZEBRA_RUN_RE, text)
    if not m:
        return None
    tokens, tok_s = int(m.group(1)), float(m.group(3))
    out = {
        "prompt_tokens": tokens,
        "prompt_tok_s": tok_s,
        # The printed seconds have two decimals; tokens / (tok/s) is finer for short prompts.
        "first_token_s": first_token_s(tokens, tok_s),
        "gen_tokens": int(m.group(4)),
        "gen_tok_s": float(m.group(6)),
    }
    if m.group(7):
        out["draft_accepted"], out["draft_guessed"] = int(m.group(7)), int(m.group(8))
    cached = last(ZEBRA_CACHED_RE, text)
    out["cached_tokens"] = int(cached.group(1)) if cached else 0
    return out


def parse_mlx_generate(text):
    """`mlx_lm.generate` stats (verbose output of mlx_lm/generate.py, generate())."""
    p, g = last(MLX_PROMPT_RE, text), last(MLX_GEN_RE, text)
    if not p or not g:
        return None
    tokens, tok_s = int(p.group(1)), float(p.group(2))
    out = {
        "prompt_tokens": tokens,
        "prompt_tok_s": tok_s,
        "first_token_s": first_token_s(tokens, tok_s),
        "gen_tokens": int(g.group(1)),
        "gen_tok_s": float(g.group(2)),
    }
    peak = last(MLX_PEAK_RE, text)
    if peak:
        out["mlx_peak_gb"] = float(peak.group(1))
    return out


def parse_time_l(text):
    """Peak memory in GiB from macOS `/usr/bin/time -l` (footprint, else resident size)."""
    m = last(TIME_FOOTPRINT_RE, text) or last(TIME_RSS_RE, text)
    return round(int(m.group(1)) / GIB, 3) if m else None


def parse_vm_stat(text):
    """Bytes that can be had without swapping: free + inactive + speculative pages."""
    size = re.search(r"page size of (\d+) bytes", text)
    pages = 0
    for name in ("free", "inactive", "speculative"):
        m = re.search(r"Pages %s:\s+(\d+)\." % name, text)
        if not m:
            return None
        pages += int(m.group(1))
    return pages * int(size.group(1)) if size else None


def parse_sse_line(line):
    """One line of a streamed reply -> (text piece, usage dict, done)."""
    if not line.startswith("data:"):
        return "", None, False
    data = line[5:].strip()
    if data == "[DONE]":
        return "", None, True
    try:
        obj = json.loads(data)
    except ValueError:
        return "", None, False
    piece = ""
    for choice in obj.get("choices") or []:
        delta = choice.get("delta") or {}
        piece += (delta.get("content") or "") + (delta.get("reasoning") or "") + (choice.get("text") or "")
    return piece, obj.get("usage"), False


# ---------------------------------------------------------------- memory

def available_bytes():
    try:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_vm_stat(text)


def total_bytes():
    try:
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10).stdout
        return int(out.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def wait_for_memory(cfg):
    """True once enough memory is available; False when the wait ran out."""
    if cfg.skip_memory_check:
        return True
    deadline = time.time() + cfg.mem_wait
    while True:
        free = available_bytes()
        if free is None:
            sys.exit("scorecard: cannot read vm_stat; this is not a Mac? (--skip-memory-check to go on anyway)")
        if free >= cfg.min_free_gib * GIB:
            return True
        if time.time() >= deadline:
            return False
        log("  waiting for memory: %.1f GiB available, %.1f wanted" % (free / GIB, cfg.min_free_gib))
        time.sleep(10)


# ---------------------------------------------------------------- processes

CURRENT = {"proc": None}  # The one model process that may be alive.


def log(msg):
    print(msg, flush=True)


def with_time(cmd):
    """Wraps a command in macOS `time -l`, which reports the peak memory footprint."""
    if sys.platform == "darwin" and os.path.exists("/usr/bin/time"):
        return ["/usr/bin/time", "-l"] + cmd
    return cmd


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def start(cmd, log_path, stdin_path=None):
    """Starts one model process in its own process group, output to a log file."""
    if CURRENT["proc"] is not None:
        raise RuntimeError("a model process is still alive")
    stdin = open(stdin_path, "rb") if stdin_path else subprocess.DEVNULL
    with open(log_path, "wb") as out:
        proc = subprocess.Popen(with_time(cmd), stdin=stdin, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    if stdin_path:
        stdin.close()
    CURRENT["proc"] = proc
    return proc


def stop(proc):
    """Ends the process group we started and returns only when all of it is gone.
    SIGINT first: `time -l` ignores it, so it still reports once the engine exits."""
    if proc is None:
        return
    pgid = proc.pid  # start_new_session made the child its group's leader.
    for sig, patience in ((signal.SIGINT, 15), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        if proc.poll() is not None and not group_alive(pgid):
            break
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        deadline = time.time() + patience
        while time.time() < deadline and (proc.poll() is None or group_alive(pgid)):
            time.sleep(0.2)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    if CURRENT["proc"] is proc:
        CURRENT["proc"] = None


def finish(proc, timeout):
    """Waits for a process we started to exit by itself; stops it on timeout."""
    try:
        proc.wait(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
    stop(proc)
    return timed_out


def stop_current(*_):
    stop(CURRENT["proc"])


def on_signal(signum, _frame):
    stop_current()
    sys.exit(128 + signum)


def read_log(path):
    with open(path, "rb") as f:
        return f.read().decode("utf-8", "replace")


# ---------------------------------------------------------------- commands

def mlx_tool(cfg, name):
    return os.path.join(cfg.mlx_bin, name) if cfg.mlx_bin else name


def zebra_run_cmd(cfg, model, prompt, sampling):
    temp = "0" if sampling == "greedy" else str(cfg.temp)
    # No --cache: `zebra run` keeps no prompt cache without it.
    return [cfg.zebra, "run", model["gguf"], "-p", prompt, "-n", str(cfg.gen_tokens), "--temp", temp,
            "--seed", str(cfg.seed), "-c", str(model["ctx"])] + cfg.zebra_args


def mlx_run_cmd(cfg, model, sampling):
    """The prompt comes on stdin (--prompt -), raw like Zebra's (no chat template)."""
    cmd = [mlx_tool(cfg, "mlx_lm.generate"), "--model", model["mlx"], "--prompt", "-", "--ignore-chat-template",
           "--max-tokens", str(cfg.gen_tokens)]
    if sampling == "greedy":
        return cmd + ["--temp", "0"]
    return cmd + ["--temp", str(cfg.temp), "--seed", str(cfg.seed), "--top-p", str(ZEBRA_TOP_P),
                  "--top-k", str(ZEBRA_TOP_K), "--min-p", str(ZEBRA_MIN_P)]


def zebra_serve_cmd(cfg, model, chats):
    return [cfg.zebra, "serve", model["gguf"], "--host", "127.0.0.1", "--port", str(cfg.zebra_port),
            "-c", str(model["ctx"]), "--parallel", str(chats), "--no-cache"] + cfg.zebra_args


def mlx_serve_cmd(cfg, model, chats):
    return [mlx_tool(cfg, "mlx_lm.server"), "--model", model["mlx"], "--host", "127.0.0.1",
            "--port", str(cfg.mlx_port), "--decode-concurrency", str(chats), "--prompt-concurrency", str(chats)]


def shown(cmd, limit=70):
    """A command for printing, long arguments (the prompt) cut short."""
    parts = []
    for a in cmd:
        a = a.replace("\n", " ")
        parts.append(a if len(a) <= limit else "'%s... [%d chars]'" % (a[:40], len(a)))
    return " ".join(parts)


# ---------------------------------------------------------------- one-shot runs

def run_once(cfg, engine, model, cell, prompt, prompt_path, log_path):
    """One `zebra run` or `mlx_lm.generate`; returns its numbers or {"error": ...}."""
    if engine == "zebra":
        cmd, stdin_path = zebra_run_cmd(cfg, model, prompt, cell["sampling"]), None
    else:
        cmd, stdin_path = mlx_run_cmd(cfg, model, cell["sampling"]), prompt_path
    t0 = time.time()
    proc = start(cmd, log_path, stdin_path)
    timed_out = finish(proc, cfg.timeout)
    wall = time.time() - t0
    text = read_log(log_path)
    if timed_out:
        return {"error": "timed out after %d s" % cfg.timeout}
    got = parse_zebra_run(text) if engine == "zebra" else parse_mlx_generate(text)
    if got is None:
        return {"error": "exit %s, no stats line (see %s)" % (proc.returncode, log_path)}
    if got.get("cached_tokens"):
        return {"error": "prompt cache was used; numbers are not a fresh read"}
    got["peak_mem_gib"] = parse_time_l(text)
    got["wall_s"] = round(wall, 2)
    return got


# ---------------------------------------------------------------- served chats

def port_in_use(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def healthy(port):
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", "/health")
        ok = conn.getresponse().status == 200
        conn.close()
        return ok
    except (OSError, http.client.HTTPException):
        return False


def wait_until_serving(proc, port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return "server exited with %s while loading" % proc.returncode
        if healthy(port):
            return None
        time.sleep(0.5)
    return "server not ready after %d s" % timeout


def chat_request(port, content, max_tokens, timeout, t0=None):
    """One streamed chat. Greedy and without a seed: mlx_lm.server does not batch
    requests that carry one. Times count from t0 (the shared start) when given."""
    body = json.dumps({
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens, "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True},
    })
    t0 = t0 if t0 is not None else time.time()
    out = {"first_token_s": None, "pieces": 0, "usage": None}
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return {"error": "HTTP %d: %s" % (resp.status, resp.read(300).decode("utf-8", "replace"))}
        while True:
            line = resp.readline()
            if not line:
                break
            piece, usage, done = parse_sse_line(line.decode("utf-8", "replace").strip())
            if piece:
                out["pieces"] += 1
                if out["first_token_s"] is None:
                    out["first_token_s"] = time.time() - t0
            if usage:
                out["usage"] = usage
            if done:
                break
        conn.close()
    except (OSError, http.client.HTTPException) as e:
        return {"error": "request failed: %s" % e}
    out["end_s"] = time.time() - t0
    return out


def chats_at_once(cfg, port, chats):
    """Sends `chats` requests at the same moment; total tokens over wall time."""
    prompts = [chat_prompt(i, cfg.serve_prompt_tokens, cfg.tokens_per_word) for i in range(chats)]
    results = [None] * chats
    gate = threading.Barrier(chats + 1)
    clock = {}

    def worker(i):
        gate.wait()
        results[i] = chat_request(port, prompts[i], cfg.gen_tokens, cfg.timeout, clock["t0"])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(chats)]
    for t in threads:
        t.start()
    clock["t0"] = time.time()
    gate.wait()
    for t in threads:
        t.join()
    errors = [r["error"] for r in results if "error" in r]
    if errors:
        return {"error": errors[0]}
    wall = max(r["end_s"] for r in results)
    usages = [r["usage"] or {} for r in results]
    # Without a usage block, streamed pieces stand in for tokens (close, not exact).
    made = sum(u.get("completion_tokens") or r["pieces"] for u, r in zip(usages, results))
    firsts = [r["first_token_s"] for r in results if r["first_token_s"] is not None]
    cached = sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for u in usages)
    return {
        "total_tok_s": round(made / wall, 2) if wall > 0 else None,
        "first_token_s": round(statistics.mean(firsts), 4) if firsts else None,
        "gen_tokens": made,
        "prompt_tokens": sum(u.get("prompt_tokens") or 0 for u in usages),
        "cached_tokens": cached,
        "wall_s": round(wall, 2),
    }


def serve_once(cfg, engine, model, cell, log_path):
    """Starts one server, warms it, measures the chats, stops it."""
    chats = cell["chats"]
    port = cfg.zebra_port if engine == "zebra" else cfg.mlx_port
    if port_in_use(port):
        return {"error": "port %d is in use by something else; left alone" % port}
    cmd = zebra_serve_cmd(cfg, model, chats) if engine == "zebra" else mlx_serve_cmd(cfg, model, chats)
    proc = start(cmd, log_path)
    try:
        problem = wait_until_serving(proc, port, cfg.load_timeout)
        if problem:
            return {"error": problem}
        # A short first request, so neither engine's first use is in the numbers.
        warm = chat_request(port, "Warm up: say hello.", 8, cfg.timeout)
        if "error" in warm:
            return {"error": "warm-up: " + warm["error"]}
        got = chats_at_once(cfg, port, chats)
    finally:
        stop(proc)
    if "error" not in got:
        got["peak_mem_gib"] = parse_time_l(read_log(log_path))
    return got


# ---------------------------------------------------------------- the grid

def all_cells():
    cells = []
    for kind in KINDS:
        for length in PROMPT_LENGTHS:
            for sampling in SAMPLINGS:
                cells.append({"id": "run-%s-%d-%s" % (kind, length, sampling), "type": "run",
                              "kind": kind, "length": length, "sampling": sampling})
    for n in CHATS:
        cells.append({"id": "serve-chats-%d" % n, "type": "serve", "chats": n})
    return cells


def matches(patterns, name):
    return not patterns or any(fnmatch.fnmatch(name, p) or p in name for p in patterns)


def context_needed(cfg, cell):
    """Tokens of context a cell needs; 10% over the target, as lengths are estimates."""
    if cell["type"] == "serve":
        return cfg.serve_prompt_tokens * 2 + cfg.gen_tokens
    return int(cell["length"] * 1.1) + cfg.gen_tokens


RUN_METRICS = ["prompt_tok_s", "gen_tok_s", "first_token_s", "peak_mem_gib"]
SERVE_METRICS = ["total_tok_s", "first_token_s", "peak_mem_gib"]
EXTRA = ["prompt_tokens", "gen_tokens", "mlx_peak_gb", "draft_accepted", "draft_guessed", "cached_tokens"]


def medians(runs):
    out = {}
    for key in RUN_METRICS + SERVE_METRICS + EXTRA:
        values = [r[key] for r in runs if r.get(key) is not None]
        if values:
            out[key] = statistics.median(values)
    return out


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def measure_cell(cfg, model, cell):
    """Zebra, MLX, Zebra, MLX, ... `reps` times; the record for results.jsonl."""
    record = {"model": model["name"], "cell": cell["id"], "type": cell["type"], "reps": cfg.reps,
              "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": {e: [] for e in ENGINES}}
    prompt = prompt_path = None
    if cell["type"] == "run":
        prompt = build_prompt(cell["kind"], cell["length"], cfg.tokens_per_word)
        prompt_path = os.path.join(cfg.out, "prompts", "%s-%d.txt" % (cell["kind"], cell["length"]))
        with open(prompt_path, "w") as f:
            f.write(prompt)
        record["prompt_md5"] = hashlib.md5(prompt.encode()).hexdigest()
    for rep in range(1, cfg.reps + 1):
        for engine in ENGINES:
            if not wait_for_memory(cfg):
                record["status"] = "skipped: low memory"
                return record
            log_path = os.path.join(cfg.out, "logs", "%s__%s__%s_%d.log" % (safe(model["name"]), cell["id"], engine, rep))
            if cell["type"] == "run":
                got = run_once(cfg, engine, model, cell, prompt, prompt_path, log_path)
            else:
                got = serve_once(cfg, engine, model, cell, log_path)
            record["runs"][engine].append(got)
            log("    %s #%d: %s" % (engine, rep, got.get("error") or brief(got)))
            time.sleep(cfg.pause)
    errors = [r["error"] for e in ENGINES for r in record["runs"][e] if "error" in r]
    record["status"] = "error: " + errors[0] if errors else "ok"
    for engine in ENGINES:
        record[engine] = medians([r for r in record["runs"][engine] if "error" not in r])
    return record


def brief(got):
    keys = ["prompt_tokens", "prompt_tok_s", "gen_tok_s", "total_tok_s", "first_token_s", "peak_mem_gib"]
    return ", ".join("%s=%s" % (k, got[k]) for k in keys if got.get(k) is not None)


# ---------------------------------------------------------------- results

def load_results(path):
    """The latest record for each (model, cell)."""
    latest = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    latest[(r["model"], r["cell"])] = r
                except (ValueError, KeyError):
                    continue
    return latest


def append_result(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


METRIC_NAMES = {
    "prompt_tok_s": ("Prompt tok/s", True), "gen_tok_s": ("Generation tok/s", True),
    "total_tok_s": ("Total tok/s, all chats", True), "first_token_s": ("First token, s", False),
    "peak_mem_gib": ("Peak memory, GiB", False),
}


def ratio(metric, zebra, mlx):
    """Above 1: Zebra is better (faster, or smaller for memory)."""
    if not zebra or not mlx:
        return None
    return zebra / mlx if METRIC_NAMES[metric][1] else mlx / zebra


def mark(metric, r):
    if r is None or r >= SLOWER_BELOW:
        return ""
    return "more memory" if metric == "peak_mem_gib" else "**SLOWER %.0f%%**" % ((1 - r) * 100)


def fmt(v):
    if v is None:
        return "–"
    return "%.3f" % v if v < 10 else "%.1f" % v


def cell_rows(record):
    """Table rows for one cell: one per metric."""
    if record["status"] != "ok":
        return [("| %s | – | – | – | – | %s |" % (record["cell"], record["status"]), None)]
    z, m = record["zebra"], record["mlx"]
    tokens = "%s / %s" % (int(z.get("prompt_tokens", 0)), int(m.get("prompt_tokens", 0)))
    rows = []
    for metric in (RUN_METRICS if record["type"] == "run" else SERVE_METRICS):
        r = ratio(metric, z.get(metric), m.get(metric))
        label = "%s (%s prompt tokens)" % (record["cell"], tokens) if not rows else ""
        line = "| %s | %s | %s | %s | %s | %s |" % (
            label, METRIC_NAMES[metric][0], fmt(z.get(metric)), fmt(m.get(metric)),
            "%.2f" % r if r else "–", mark(metric, r))
        slower = r is not None and r < SLOWER_BELOW and metric != "peak_mem_gib"
        rows.append((line, (r, record["model"], record["cell"], METRIC_NAMES[metric][0]) if slower else None))
    return rows


def write_markdown(cfg, results):
    order = {c["id"]: i for i, c in enumerate(all_cells())}
    lines = ["# Scorecard: Zebra against MLX", "",
             "Medians of %d alternating runs (Zebra, MLX, Zebra, MLX, ...). Ratio above 1: Zebra is better "
             "(tok/s: Zebra / MLX; seconds and memory: MLX / Zebra). **SLOWER** marks every speed "
             "number where Zebra is more than 2%% behind." % cfg.reps, "",
             "First token: for `run` cells, prompt tokens / prompt tok/s (model load not counted); for "
             "`serve` cells, the mean time to the first streamed piece. Peak memory: the process's peak "
             "footprint from `/usr/bin/time -l`.", ""]
    slower, body = [], []
    for name in sorted({k[0] for k in results}):
        body += ["## %s" % name, "", "| Cell | Metric | Zebra | MLX | Ratio | |", "|---|---|---|---|---|---|"]
        records = [r for (m, _), r in results.items() if m == name]
        for record in sorted(records, key=lambda r: order.get(r["cell"], 999)):
            for line, slow in cell_rows(record):
                body.append(line)
                if slow:
                    slower.append(slow)
        body.append("")
    lines += ["## Where Zebra is slower (worst first)", ""]
    if slower:
        lines += ["| Model | Cell | Metric | Ratio |", "|---|---|---|---|"]
        lines += ["| %s | %s | %s | %.2f |" % (m, c, metric, r) for r, m, c, metric in sorted(slower)]
    else:
        lines.append("Nowhere by more than 2% in the cells measured so far.")
    lines.append("")
    with open(os.path.join(cfg.out, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines + body))


# ---------------------------------------------------------------- plan and main

def plan(cfg, models):
    """(model, cell, reason to skip or None) for everything the filters let through."""
    out = []
    for model in models:
        if not matches(cfg.only_model, model["name"]):
            continue
        for cell in all_cells():
            if not matches(cfg.only, cell["id"]):
                continue
            need = context_needed(cfg, cell)
            skip = "skipped: needs %d tokens of context, model has %d" % (need, model["ctx"]) if need > model["ctx"] else None
            out.append((model, cell, skip))
    return out


def print_dry_run(cfg, todo, results):
    for model, cell, skip in todo:
        done = results.get((model["name"], cell["id"]), {}).get("status") == "ok"
        log("%s / %s%s" % (model["name"], cell["id"], "  [done already]" if done else ""))
        if skip:
            log("  " + skip)
            continue
        if cell["type"] == "run":
            prompt = build_prompt(cell["kind"], cell["length"], cfg.tokens_per_word)
            log("  prompt: %d words, about %d tokens" % (len(prompt.split()), len(prompt.split()) * cfg.tokens_per_word))
            log("  zebra: " + shown(zebra_run_cmd(cfg, model, prompt, cell["sampling"])))
            log("  mlx:   " + shown(mlx_run_cmd(cfg, model, cell["sampling"])) + " < PROMPT_FILE")
        else:
            log("  zebra: " + shown(zebra_serve_cmd(cfg, model, cell["chats"])))
            log("  mlx:   " + shown(mlx_serve_cmd(cfg, model, cell["chats"])))
            log("  then %d streamed chat(s) at once, about %d prompt tokens each" % (cell["chats"], cfg.serve_prompt_tokens))
        log("  order: %s" % ", ".join(ENGINES * cfg.reps))


def parse_models(cfg):
    contexts = dict(item.split("=", 1) for item in cfg.model_context)
    models = []
    for name, gguf, mlx in cfg.model or []:
        models.append({"name": name, "gguf": gguf, "mlx": mlx, "ctx": int(contexts.get(name, cfg.max_context))})
    return models


def check_setup(cfg, models):
    for port in (cfg.zebra_port, cfg.mlx_port):
        if port in FORBIDDEN_PORTS:
            sys.exit("scorecard: port %d belongs to another service here; choose another" % port)
    if cfg.zebra_port == cfg.mlx_port:
        sys.exit("scorecard: the two ports must differ")
    if cfg.dry_run:
        return
    if not os.path.exists(cfg.zebra):
        sys.exit("scorecard: no zebra binary at %s" % cfg.zebra)
    for tool in ("mlx_lm.generate", "mlx_lm.server"):
        if not shutil.which(mlx_tool(cfg, tool)):
            sys.exit("scorecard: %s not found (see README.md; --mlx-bin VENV/bin)" % tool)
    for model in models:
        if not os.path.exists(model["gguf"]):
            sys.exit("scorecard: no file %s" % model["gguf"])


def arguments():
    p = argparse.ArgumentParser(description="Zebra against MLX scorecard (see README.md).")
    p.add_argument("--zebra", default="target/release/zebra", help="path to the zebra binary")
    p.add_argument("--model", nargs=3, action="append", metavar=("NAME", "GGUF", "MLX"),
                   help="a pair of the same weights: a name, Zebra's GGUF file, MLX's folder or repo; repeatable")
    p.add_argument("--out", default="scorecard-out", help="output folder (results.jsonl, RESULTS.md, logs/)")
    p.add_argument("--mlx-bin", default="", help="folder holding mlx_lm.generate and mlx_lm.server (a venv's bin)")
    p.add_argument("--only", action="append", default=[], metavar="CELL",
                   help="only cells matching this glob or substring, e.g. 'run-summary-600-*' or 'serve'; repeatable")
    p.add_argument("--only-model", action="append", default=[], metavar="NAME", help="only these models; repeatable")
    p.add_argument("--max-context", type=int, default=16384, help="context tokens; cells needing more are skipped")
    p.add_argument("--model-context", action="append", default=[], metavar="NAME=N", help="--max-context for one model")
    p.add_argument("--reps", type=int, default=3, help="runs per engine per cell (median is reported)")
    p.add_argument("--gen-tokens", type=int, default=200)
    p.add_argument("--temp", type=float, default=0.7, help="temperature of the sampled cells")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokens-per-word", type=float, default=1.3, help="used to size prompts; real counts are recorded")
    p.add_argument("--serve-prompt-tokens", type=int, default=140)
    p.add_argument("--zebra-port", type=int, default=8091)
    p.add_argument("--mlx-port", type=int, default=8092)
    p.add_argument("--zebra-args", default="", help="extra flags for zebra run/serve, e.g. '--draft 0'")
    p.add_argument("--min-free-gib", type=float, default=5.0, help="memory that must be available before a process starts")
    p.add_argument("--mem-wait", type=int, default=300, help="seconds to wait for memory before skipping the cell")
    p.add_argument("--skip-memory-check", action="store_true", help="for testing off a Mac only")
    p.add_argument("--timeout", type=int, default=900, help="seconds for one run or one request")
    p.add_argument("--load-timeout", type=int, default=180, help="seconds for a server to come up")
    p.add_argument("--pause", type=float, default=3.0, help="seconds of rest after each process")
    p.add_argument("--redo", action="store_true", help="measure again cells that are already done")
    p.add_argument("--dry-run", action="store_true", help="print the plan and commands; run nothing")
    p.add_argument("--report-only", action="store_true", help="rewrite RESULTS.md from results.jsonl; run nothing")
    p.add_argument("--self-test", action="store_true", help="check the parsers on sample output; run nothing")
    cfg = p.parse_args()
    cfg.zebra_args = cfg.zebra_args.split()
    return cfg


def main():
    cfg = arguments()
    if cfg.self_test:
        return self_test()
    results_path = os.path.join(cfg.out, "results.jsonl")
    results = load_results(results_path)
    if cfg.report_only:
        write_markdown(cfg, results)
        return log("wrote " + os.path.join(cfg.out, "RESULTS.md"))
    models = parse_models(cfg)
    if not models:
        sys.exit("scorecard: give at least one --model NAME GGUF MLX")
    check_setup(cfg, models)
    todo = plan(cfg, models)
    if cfg.dry_run:
        return print_dry_run(cfg, todo, results)
    for sub in ("logs", "prompts"):
        os.makedirs(os.path.join(cfg.out, sub), exist_ok=True)
    atexit.register(stop_current)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    total = total_bytes()
    log("memory: %s GiB in the machine; %d cell(s) planned" % ("%.0f" % (total / GIB) if total else "?", len(todo)))
    for model, cell, skip in todo:
        key = (model["name"], cell["id"])
        if not cfg.redo and results.get(key, {}).get("status") == "ok":
            log("%s / %s: done already" % key)
            continue
        log("%s / %s" % key)
        if skip:
            record = {"model": key[0], "cell": key[1], "type": cell["type"], "status": skip}
        else:
            record = measure_cell(cfg, model, cell)
        log("  -> " + record["status"])
        if results.get(key, {}).get("status") == record["status"] and skip:
            continue
        append_result(results_path, record)
        results[key] = record
        write_markdown(cfg, results)
    log("wrote %s and %s" % (results_path, os.path.join(cfg.out, "RESULTS.md")))


# ---------------------------------------------------------------- self-test

def self_test():
    z = parse_zebra_run(
        "Once upon a time there was\n[zebra] prompt 600 tokens in 0.41s (1463.4 tok/s) · generated 199 in 3.25s "
        "(61.2 tok/s) · guesses 29/52 accepted in 30 checks, 1 near-ties redone\n")
    assert z["prompt_tokens"] == 600 and z["prompt_tok_s"] == 1463.4 and z["gen_tok_s"] == 61.2, z
    assert z["gen_tokens"] == 199 and z["draft_accepted"] == 29 and z["cached_tokens"] == 0, z
    assert abs(z["first_token_s"] - 0.41) < 0.001, z
    cached = parse_zebra_run(
        "[zebra] prompt 5819 tokens in 0.14s (41564.3 tok/s) · generated 99 in 1.60s (61.9 tok/s) · guesses 0/0 "
        "accepted in 0 checks, 0 near-ties redone\n[zebra] 5800 of the prompt's 5819 tokens came from the prompt cache\n")
    assert cached["cached_tokens"] == 5800, cached
    assert parse_zebra_run("zebra: model.gguf: No such file") is None
    m = parse_mlx_generate(
        "==========\nPrompt: 1 tokens, 9.000 tokens-per-sec\nsome text\n==========\n"
        "Prompt: 601 tokens, 1512.345 tokens-per-sec\nGeneration: 200 tokens, 61.700 tokens-per-sec\n"
        "Peak memory: 2.352 GB\n")
    assert m["prompt_tokens"] == 601 and m["prompt_tok_s"] == 1512.345 and m["gen_tok_s"] == 61.7, m
    assert m["mlx_peak_gb"] == 2.352 and parse_mlx_generate("Traceback") is None, m
    t = "        4.03 real         3.10 user\n          2052063232  maximum resident set size\n" \
        "          2147483648  peak memory footprint\n"
    assert parse_time_l(t) == 2.0 and parse_time_l("nothing") is None
    vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                  100000.\n" \
         "Pages active:                400000.\nPages inactive:              200000.\n" \
         "Pages speculative:            27680.\nPages wired down:            150000.\n"
    assert parse_vm_stat(vm) == 327680 * 16384 and parse_vm_stat("") is None
    assert parse_sse_line('data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}') == ("", None, False)
    assert parse_sse_line('data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":null}]}')[0] == "Hi"
    piece, usage, done = parse_sse_line('data: {"choices":[],"usage":{"prompt_tokens":140,"completion_tokens":200}}')
    assert usage["completion_tokens"] == 200 and not done
    assert parse_sse_line("data: [DONE]")[2] and parse_sse_line(": keep-alive") == ("", None, False)
    assert build_prompt("summary", 600, 1.3) == build_prompt("summary", 600, 1.3)
    for target in PROMPT_LENGTHS:
        words = len(build_prompt("story", target, 1.3).split())
        assert abs(words * 1.3 - target) < 0.1 * target + 20, (target, words)
    assert chat_prompt(0, 140, 1.3).split()[0] != chat_prompt(1, 140, 1.3).split()[0]
    assert len(all_cells()) == 32 and matches(["run-*-600-*"], "run-story-600-greedy") and not matches(["serve"], "run-x")
    assert abs(ratio("gen_tok_s", 50, 100) - 0.5) < 1e-9 and abs(ratio("first_token_s", 2, 1) - 0.5) < 1e-9
    assert "SLOWER 50%" in mark("gen_tok_s", 0.5) and mark("gen_tok_s", 0.985) == "" and mark("peak_mem_gib", 0.5) == "more memory"
    log("self-test: ok")


if __name__ == "__main__":
    main()
