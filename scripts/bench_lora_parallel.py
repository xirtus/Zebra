#!/usr/bin/env python3
"""Aggregate tokens/s of `zebra serve --parallel P` with and without crafts.

  python3 scripts/bench_lora_parallel.py --bin old=PATH --bin new=PATH \
      --model MODEL.gguf --craft-a DIR --craft-b DIR --out raw.json

For each binary and each P it starts one server with both crafts loaded, then
for each scenario (bare: no crafts; same: every request mounts "a"; mixed:
requests alternate "a" and "b") fires P chat requests at once (temperature 0,
max_tokens 128, stream off): one warm-up round, then ROUNDS measured ones.
A round's figure is the sum of completion tokens over the wall time from the
first request's start to the last one's finish. Standard library only.

With --interleave every binary's server for a P is up at once (the others sit
idle) and the binaries take turns round by round, in alternating order, each
round waiting for the GPU to be idle first (macOS: ioreg's "Device Utilization
%"). That is the mode to use on a machine other work shares: whatever else
loads the GPU then hits the binaries alike, and the best round of each is the
figure least touched by it.
"""
import argparse, json, re, statistics, subprocess, sys, threading, time, urllib.request

TOPICS = ["the tides", "a lighthouse", "bread baking", "glaciers", "honey bees",
          "steam engines", "coral reefs", "the printing press"]


def post(port, body, out, i):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out[i] = json.load(r)["usage"]["completion_tokens"]


def one_round(port, p, scenario, tag, scale):
    out = [0] * p
    threads = []
    for i in range(p):
        body = {"messages": [{"role": "user", "content": f"Write a long, detailed essay about {TOPICS[i % len(TOPICS)]}. (run {tag})"}],
                "temperature": 0, "max_tokens": 128, "stream": False}
        if scenario == "same":
            body["crafts"] = [{"id": "a", "scale": scale}]
        elif scenario == "mixed":
            body["crafts"] = [{"id": "a" if i % 2 == 0 else "b", "scale": scale}]
        threads.append(threading.Thread(target=post, args=(port, body, out, i)))
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    dt = time.perf_counter() - t0
    return {"tokens": sum(out), "seconds": round(dt, 4), "tok_s": round(sum(out) / dt, 2)}


def wait_up(port, proc):
    for _ in range(600):
        if proc.poll() is not None:
            sys.exit(f"server exited with {proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1).read()
            return
        except OSError:
            time.sleep(0.2)
    sys.exit("server did not come up")


def gpu_busy():
    """The GPU's utilisation in percent, or None where ioreg cannot say."""
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else None


def wait_idle(limit=300.0):
    """Waits until the GPU has been idle for three looks; seconds waited, and whether it got there."""
    t0 = time.perf_counter()
    calm = 0
    while time.perf_counter() - t0 < limit:
        u = gpu_busy()
        if u is None:
            return 0.0, True
        calm = calm + 1 if u < 15 else 0
        if calm >= 3:
            return round(time.perf_counter() - t0, 1), True
        time.sleep(0.5)
    return round(time.perf_counter() - t0, 1), False


def start(path, a, p, port, name):
    cmd = [path, "serve", a.model, "--port", str(port), "--parallel", str(p), "--no-cache",
           "--craft", f"a={a.craft_a}", "--craft", f"b={a.craft_b}"] + a.serve_arg
    log = open(f"{a.out}.{name}.p{p}.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    wait_up(port, proc)
    return proc


def stop(proc):
    proc.terminate()
    proc.wait()
    time.sleep(1)


def record(results, a, name, p, sc, rounds):
    med = statistics.median(r["tok_s"] for r in rounds)
    best = max(r["tok_s"] for r in rounds)
    results.append({"bin": name, "parallel": p, "scenario": sc, "median_tok_s": med, "best_tok_s": best, "rounds": rounds})
    print(f"{name:>4} P={p} {sc:<5} median {med:7.2f} best {best:7.2f} tok/s  {[r['tok_s'] for r in rounds]} tokens {[r['tokens'] for r in rounds]}", flush=True)
    json.dump(results, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--model", required=True)
    ap.add_argument("--craft-a", required=True)
    ap.add_argument("--craft-b", required=True)
    ap.add_argument("--parallel", default="1,2,4,8")
    ap.add_argument("--scenarios", default="bare,same,mixed")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--craft-scale", type=float, default=1.0,
                    help="scale the crafts are mounted at; a small one keeps an adapter trained on short answers from ending the reply early, and costs the GPU the same")
    ap.add_argument("--interleave", action="store_true", help="binaries take turns round by round, each round after the GPU is idle")
    ap.add_argument("--port", type=int, default=8791)
    ap.add_argument("--serve-arg", action="append", default=[], help="extra argument for `zebra serve`")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bins = [spec.split("=", 1) for spec in a.bin]
    results = []
    for p in [int(x) for x in a.parallel.split(",")]:
        if not a.interleave:
            for name, path in bins:
                proc = start(path, a, p, a.port, name)
                try:
                    for sc in a.scenarios.split(","):
                        one_round(a.port, p, sc, "warm", a.craft_scale)
                        record(results, a, name, p, sc, [one_round(a.port, p, sc, k, a.craft_scale) for k in range(a.rounds)])
                finally:
                    stop(proc)
            continue
        procs = []
        try:
            for i, (name, path) in enumerate(bins):
                procs.append(start(path, a, p, a.port + i, name))
            for sc in a.scenarios.split(","):
                rounds = {name: [] for name, _ in bins}
                for i in range(len(bins)):
                    one_round(a.port + i, p, sc, "warm", a.craft_scale)
                for k in range(a.rounds):
                    order = list(range(len(bins)))
                    if k % 2:
                        order.reverse()
                    for i in order:
                        waited, idle = wait_idle()
                        r = one_round(a.port + i, p, sc, k, a.craft_scale)
                        r["waited_for_gpu_s"] = waited
                        r["gpu_idle_at_start"] = idle
                        rounds[bins[i][0]].append(r)
                for name, _ in bins:
                    record(results, a, name, p, sc, rounds[name])
        finally:
            for proc in procs:
                stop(proc)


if __name__ == "__main__":
    main()
