#!/usr/bin/env python3
"""ABBA: candidate (rebased 4082) vs baseline (main 9e5ad6817), same session.
Workload A: tp1 config both binaries, C B B C order.
Workload B: candidate tp16 vs baseline tp1, C B B C order.
Tier pinned via diag flags; power limits recorded per run.
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, "/tmp/flex-bench")
import driver as d1   # noqa: E402
import driver6 as d6  # noqa: E402

BASE, OUT = d1.BASE, d1.OUT
CAND = ("/home/greg/llm/.worktrees/pr4082-validate/bin/basalt",
        "/home/greg/llm/.worktrees/pr4082-validate")
BASEBIN = ("/home/greg/llm/.worktrees/pr4082-baseline/bin/basalt",
           "/home/greg/llm/.worktrees/pr4082-baseline")


def record(rec):
    d1.record({"arm": "abba4082", **rec})


def power_limits():
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", "1,2", "--query-gpu=index,power.limit,power.draw",
             "--format=csv,noheader"], capture_output=True, text=True,
            timeout=20).stdout.strip()
        return out
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


def placement_line():
    cands = glob.glob(os.path.expanduser("~/.cache/basalt/*/engine.log"))
    if not cands:
        return None
    newest = max(cands, key=os.path.getmtime)
    try:
        for line in reversed(open(newest, errors="ignore").readlines()):
            if "tensor-mode experts:" in line:
                return line.strip()
    except OSError:
        pass
    return None


def start(bin_cwd, cfg_name, tag):
    binary, cwd = bin_cwd
    log_path = os.path.join(OUT, f"server-{tag}.log")
    env = dict(os.environ)
    env["BASALT_GRANT_LOG"] = os.path.join(OUT, f"grants-{tag}.jsonl")
    log_fh = open(log_path, "ab")
    proc = subprocess.Popen(
        [binary, "serve", "--config", os.path.join(BASE, cfg_name),
         "--port", "8093", "--host", "127.0.0.1"],
        cwd=cwd, stdout=log_fh, stderr=subprocess.STDOUT,
        start_new_session=True, env=env)
    t0 = time.time()
    deadline = t0 + 900
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}, see {log_path}")
        try:
            with urllib.request.urlopen(d1.HEALTH, timeout=5) as resp:
                if resp.status == 200:
                    break
        except Exception:
            pass
        time.sleep(2)
    else:
        raise RuntimeError(f"not healthy in 900s, see {log_path}")
    d1.probe()
    return proc, round(time.time() - t0, 3), log_path


def run_one(side, bin_cwd, cfg_name, tag, workload, prompts):
    print(f"=== ABBA {tag} {side} {workload} ({cfg_name}) ===", flush=True)
    pw = power_limits()
    proc = None
    try:
        proc, startup_s, log_path = start(bin_cwd, cfg_name, tag)
        time.sleep(3)
        placement = placement_line()
        record({"side": side, "config": cfg_name, "workload": "startup",
                "startup_s": startup_s, "power": pw, "placement": placement,
                "log": log_path})
        if workload == "A":
            r = d6.collect(prompts[0], d1.DECODE)
            record({"side": side, "config": cfg_name, "workload": "A_single",
                    "startup_s": startup_s, "power": pw,
                    "placement": placement, **r})
        else:
            results = [None] * 10
            barrier = threading.Barrier(10)

            def worker(i):
                barrier.wait()
                results[i] = d6.collect(prompts[i], d1.DECODE)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
            t0 = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            makespan = round(time.time() - t0, 3)
            for i, r in enumerate(results):
                record({"side": side, "config": cfg_name,
                        "workload": "B_conc10", "idx": i,
                        "makespan_s": makespan, "startup_s": startup_s,
                        "power": pw, "placement": placement, **(r or {})})
            print(f"{tag} B makespan {makespan}", flush=True)
    except Exception as e:  # noqa: BLE001
        record({"side": side, "config": cfg_name, "workload": "ARM_ERROR",
                "error": f"{type(e).__name__}: {e}"})
        print(f"!!! {tag} failed: {e}", flush=True)
    finally:
        if proc is not None:
            d1.stop_server(proc)
        time.sleep(3)


def main():
    prompts = d1.make_prompts()
    # A workload: candidate-tp1, baseline-tp1, baseline-tp1, candidate-tp1
    run_one("candidate", CAND, "abba-tp1.json", "abba-A-C1", "A", prompts)
    run_one("baseline", BASEBIN, "abba-tp1.json", "abba-A-B1", "A", prompts)
    run_one("baseline", BASEBIN, "abba-tp1.json", "abba-A-B2", "A", prompts)
    run_one("candidate", CAND, "abba-tp1.json", "abba-A-C2", "A", prompts)
    # B workload: candidate-tp16, baseline-tp1, baseline-tp1, candidate-tp16
    run_one("candidate", CAND, "abba-tp16.json", "abba-B-C1", "B", prompts)
    run_one("baseline", BASEBIN, "abba-tp1.json", "abba-B-B1", "B", prompts)
    run_one("baseline", BASEBIN, "abba-tp1.json", "abba-B-B2", "B", prompts)
    run_one("candidate", CAND, "abba-tp16.json", "abba-B-C2", "B", prompts)
    print("ABBA DONE", flush=True)


if __name__ == "__main__":
    main()
