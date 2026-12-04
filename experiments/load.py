# load.py -- put background CPU load on the Pi on a schedule, for E4/E5
# AI-assisted code generation for this non-researched load code

"""Put background CPU load on the Pi on a schedule: the compute version of shape.py.

A trace file says how many cores to keep busy from each time on:

    t_s,busy
    0,0
    120,4

Each busy core is a process spinning in a tight loop. That competes with the
model for the CPU (like another app sharing the device) and heats the Pi, so
the same runs show both the slowdown and the temperature rise.

Run on the Pi, from the repo root (run_queue.py starts it for you):

    python -m experiments.load --trace experiments/traces/load_on.csv --duration 360
    python -m experiments.load --busy 4 --duration 90          # constant load, for calibration

Logs every change to experiments/logs/load_*.csv (or --log): t_wall, t_rel_s,
event (set/clear), busy, trace. All spinning processes are stopped on exit,
Ctrl-C or SIGTERM.
"""
import argparse
import csv
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_trace(path):
    """Read (t_s, busy) pairs, checking the trace makes sense."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    fields = [name.strip() for name in (reader.fieldnames or [])]
    if fields[:2] != ["t_s", "busy"]:
        sys.exit(f"{path}: the first line must be the header 't_s,busy', got {reader.fieldnames}")
    reader.fieldnames = fields
    rows = [(float(r["t_s"]), int(r["busy"])) for r in reader]
    if not rows or rows[0][0] != 0:
        sys.exit(f"{path}: needs at least one row, and the first must be at t_s = 0")
    times = [t for t, _ in rows]
    if times != sorted(times) or len(set(times)) != len(times):
        sys.exit(f"{path}: t_s must strictly increase")
    if any(b < 0 for _, b in rows):
        sys.exit(f"{path}: busy can't be negative")
    return rows


def spin(parent):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # the parent stops us
    n = 0
    while True:                                       # burn CPU
        n += 1
        if n == 5_000_000:                            # every fraction of a second:
            n = 0
            if os.getppid() != parent:                # parent gone (even if SIGKILLed)? stop
                return


class Load:
    def __init__(self):
        self.procs = []

    def set(self, busy):
        while len(self.procs) < busy:
            p = mp.Process(target=spin, args=(os.getpid(),), daemon=True)
            p.start()
            self.procs.append(p)
        while len(self.procs) > busy:
            p = self.procs.pop()
            p.terminate()
            p.join(timeout=2)

    def clear(self):
        self.set(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", help="CSV with t_s,busy")
    src.add_argument("--busy", type=int, help="constant number of busy cores instead of a trace")
    ap.add_argument("--duration", type=float, required=True, help="seconds before stopping all load")
    ap.add_argument("--log", default=None, help="log file (default experiments/logs/load_<time>.csv)")
    args = ap.parse_args()

    trace = load_trace(args.trace) if args.trace else [(0.0, args.busy)]
    cores = os.cpu_count() or 4
    if any(b > cores for _, b in trace):
        sys.exit(f"This machine has {cores} cores; the trace asks for more busy cores than that.")
    name = Path(args.trace).stem if args.trace else f"busy{args.busy}"
    log_path = Path(args.log) if args.log else ROOT / "experiments" / "logs" / f"load_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def on_term(signum, frame):
        sys.exit(0)                                   # run the finally block below
    signal.signal(signal.SIGTERM, on_term)

    load = Load()
    start = time.time()
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_wall", "t_rel_s", "event", "busy", "trace"])

        def log(event, busy):
            now = time.time()
            w.writerow([f"{now:.3f}", f"{now - start:.3f}", event, busy, name])
            f.flush()
            print(f"  t = {now - start:7.2f} s   " + (f"{busy} busy cores" if event == "set" else "load removed"),
                  flush=True)

        print(f"Load from {args.trace or f'--busy {args.busy}'} on {os.cpu_count()} cores; logging to {log_path}")
        try:
            for t_s, busy in trace:
                if t_s > args.duration:
                    break
                time.sleep(max(0.0, start + t_s - time.time()))
                load.set(busy)
                log("set", busy)
            time.sleep(max(0.0, start + args.duration - time.time()))
        except KeyboardInterrupt:
            pass
        finally:
            load.clear()
            log("clear", "")


if __name__ == "__main__":
    main()
