# run_queue.py -- run an experiment's whole controller line-up on the Pi, unattended
# AI-assisted code generation for this non-researched run queue code

"""Run an experiment's whole controller line-up on the Pi, unattended.

For every seed and controller: start shape.py with the experiment's trace,
run pi_client for the experiment's duration, stop the shaping, cool down,
move on. Run it inside tmux over `ssh pi`, with laptop_server running:

    tmux new -s runs
    python -m experiments.run_queue --experiment e1 --runs 1 --dry-run    # look first
    python -m experiments.run_queue --experiment e2 --runs 3
    python -m experiments.run_queue --experiment e4 --runs 3      # compute drift: also starts load.py

Logs go to experiments/logs/<experiment>/: one <controller>_s<seed>.csv per
run from pi_client, one shape_<controller>_s<seed>.csv per run from shape.py,
one load_<controller>_s<seed>.csv per run from load.py (experiments with a
load trace), and queue.log with what happened.

Safe to restart: runs that already have a finished log are skipped. Runs go in
a shuffled order per seed, so a slow drift (the laptop warming up, say) spreads
across controllers instead of landing on whichever ran last.

The drop in the trace happens that many seconds after shape.py starts, which is
a few seconds before pi_client's first logged request (model loading and
warm-up). Use the 'set' rows in the shape log, not pi_client's start, to find it.
"""
import argparse
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import config
from experiments.configs import EXPERIMENTS, experiment_lineup

ROOT = Path(__file__).resolve().parent.parent
IFACE = getattr(config, "ETH_IFACE_PI", "eth0")
LAPTOP = next((getattr(config, n) for n in ("LAPTOPADDR", "LAPTOP_IP") if hasattr(config, n)), "192.168.77.1")
PORT = getattr(config, "ZMQ_PORT", 5555)
MIN_ROWS = 50          # a log with at least this many requests counts as finished


def log_line(path, msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def count_rows(path):
    try:
        with open(path) as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def preflight():
    """Stop early, with a clear message, if the night is going to fail anyway."""
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
        sys.exit("sudo needs a password, so shape.py can't run unattended. Run `sudo -v` or fix sudoers first.")
    try:
        socket.create_connection((LAPTOP, PORT), timeout=3).close()
    except OSError as e:
        sys.exit(f"Can't reach laptop_server at {LAPTOP}:{PORT} ({e}). Start it on the laptop first.")
    stray = subprocess.run(["pgrep", "-f", "experiments.load"], capture_output=True, text=True).stdout.split()
    if stray:
        print(f"Leftover load processes found ({len(stray)}); stopping them.")
        subprocess.run(["pkill", "-f", "experiments.load"], capture_output=True)
        time.sleep(1)
    shown = subprocess.run(["tc", "qdisc", "show", "dev", IFACE], capture_output=True, text=True).stdout
    if "netem" in shown:
        print(f"Leftover shaping found on {IFACE}; clearing it.")
        subprocess.run(["sudo", "-n", "tc", "qdisc", "del", "dev", IFACE, "root"], capture_output=True)
    print("Reminder: laptop plugged in, power profile 'performance', nothing heavy running on it.")


def wait_for_shaping(shape_log, proc, timeout=20):
    """True once shape.py (or load.py) has logged its first 'set' row."""
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            if ",set," in Path(shape_log).read_text():
                return True
        except OSError:
            pass
        time.sleep(0.25)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    ap.add_argument("--runs", type=int, default=3, help="seeds per controller (default 3)")
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=None, help="seconds per run (default: the experiment's)")
    ap.add_argument("--cooldown", type=float, default=None,
                    help="seconds to wait between runs (default: the experiment's, else 10)")
    ap.add_argument("--only", default=None, help="comma-separated controller names, e.g. linucb,swlinucb")
    ap.add_argument("--no-noctx", action="store_true", help="skip the context-free LinUCB variants")
    ap.add_argument("--no-shuffle", action="store_true", help="run controllers in a fixed order")
    ap.add_argument("--server-host", default=None, help="passed to pi_client for the formula planner")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running anything")
    args = ap.parse_args()

    exp = EXPERIMENTS[args.experiment]
    trace, duration = exp["trace"], args.duration or exp["duration"]
    load_trace = exp.get("load")
    cooldown = args.cooldown if args.cooldown is not None else exp.get("cooldown", 10)
    configs = experiment_lineup(args.experiment, include_noctx=not args.no_noctx)
    if args.only:
        wanted = set(args.only.split(","))
        configs = [c for c in configs if c[0] in wanted]

    logdir = ROOT / "experiments" / "logs" / args.experiment
    logdir.mkdir(parents=True, exist_ok=True)
    qlog = logdir / "queue.log"

    jobs = []
    for seed in range(args.start_seed, args.start_seed + args.runs):
        order = list(configs)
        if not args.no_shuffle:
            random.Random(seed).shuffle(order)
        jobs += [(seed, name, flags) for name, flags in order]

    todo = [j for j in jobs if count_rows(logdir / f"{j[1]}_s{j[0]}.csv") < MIN_ROWS]
    per_run = duration + 30 + cooldown
    print(f"{args.experiment}: {len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to go, "
          f"about {len(todo) * per_run / 3600:.1f} h")
    print(f"  bandwidth trace {trace}" + (f", load trace {load_trace}" if load_trace else "")
          + f", {duration:g} s per run, {cooldown:g} s cooldown")
    print(f"  controllers: {', '.join(sorted({name for _, name, _ in jobs}))}")

    if not args.dry_run:
        preflight()
        log_line(qlog, f"start {args.experiment}: {len(todo)} runs, trace {trace}"
                 + (f", load {load_trace}" if load_trace else "") + f", {duration:g} s each")

    failures_in_a_row = 0
    for n, (seed, name, flags) in enumerate(todo, 1):
        out = logdir / f"{name}_s{seed}.csv"
        shape_log = logdir / f"shape_{name}_s{seed}.csv"
        load_log = logdir / f"load_{name}_s{seed}.csv"
        run_id = f"{args.experiment}_{name}_s{seed}"
        shape_cmd = [sys.executable, "-m", "experiments.shape", "--trace", trace,
                     "--duration", str(duration + 120), "--log", str(shape_log)]
        client_cmd = [sys.executable, "-m", "runtime.pi_client", "--duration", str(duration),
                      "--run-id", run_id, "--trace", Path(trace).stem, "--out", str(out),
                      *flags, "--seed", str(seed)]
        if args.server_host:
            client_cmd += ["--server-host", args.server_host]
        load_cmd = ([sys.executable, "-m", "experiments.load", "--trace", load_trace,
                     "--duration", str(duration + 120), "--log", str(load_log)] if load_trace else None)

        if args.dry_run:
            print(f"\n[{n}/{len(todo)}] {run_id}\n  {' '.join(shape_cmd)}"
                  + (f"\n  {' '.join(load_cmd)}" if load_cmd else "") + f"\n  {' '.join(client_cmd)}")
            continue

        log_line(qlog, f"[{n}/{len(todo)}] {run_id}")
        shape = subprocess.Popen(shape_cmd, stdout=open(logdir / "shape_stdout.txt", "a"), stderr=subprocess.STDOUT)
        load = (subprocess.Popen(load_cmd, stdout=open(logdir / "load_stdout.txt", "a"), stderr=subprocess.STDOUT)
                if load_cmd else None)
        ok = False
        try:
            if not wait_for_shaping(shape_log, shape):
                log_line(qlog, f"  shape.py did not start shaping; skipping {run_id}")
            elif load and not wait_for_shaping(load_log, load):
                log_line(qlog, f"  load.py did not start; skipping {run_id}")
            else:
                result = subprocess.run(client_cmd, timeout=duration + 300)
                rows = count_rows(out)
                ok = result.returncode == 0 and rows >= MIN_ROWS
                log_line(qlog, f"  {'ok' if ok else 'FAILED'}: exit {result.returncode}, {rows} requests logged")
        except subprocess.TimeoutExpired:
            log_line(qlog, f"  FAILED: pi_client ran past its time limit")
        finally:
            for proc in (load, shape):
                if proc is None:
                    continue
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
            subprocess.run(["sudo", "-n", "tc", "qdisc", "del", "dev", IFACE, "root"], capture_output=True)

        failures_in_a_row = 0 if ok else failures_in_a_row + 1
        if failures_in_a_row >= 3:
            log_line(qlog, "Stopping: 3 runs in a row failed, so something is broken. Check the laptop server.")
            sys.exit(1)
        time.sleep(cooldown)

    if not args.dry_run:
        log_line(qlog, f"finished {args.experiment}")


if __name__ == "__main__":
    main()
