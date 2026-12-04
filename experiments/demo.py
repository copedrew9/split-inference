# demo.py -- watch a controller fall into the stale-context trap, live
# AI-assisted code generation for this non-researched demo code - this is a demonstration of the controller's behavior in a live setting, showing how it can get trapped 

"""In-class demo: watch a controller fall into the stale-context trap, live. About 2 minutes.

Run on the Pi from the repo root, with laptop_server running on the laptop, right after
`sudo -v` in the same terminal:

    python -m experiments.demo                       # Act 1: link 50 -> 2 -> 50 Mbit/s, LinUCB
    python -m experiments.demo --controller swlinucb # the same with forgetting: it escapes
    python -m experiments.demo --act load            # Act 2: 4 busy cores on, then off, LinUCB + slowdown

Once a second it prints what the link (or the load) really is, what the controller
believes, which split it chose and the latency. At the end it prints the split chosen
each second, one line per phase. Shaping and load are always cleaned up, Ctrl-C included.

Phase lengths: 20 s, 60 s, 30 s by default. The long middle phase matters: in the
simulator LinUCB stayed trapped in 20 of 20 seeds with 60 s at 2 Mbit/s, but only 8 of
10 with 30 s (with little evidence about split 0 at 2 Mbit/s, a probe can land there).
"""
import argparse
import csv
import io
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IFACE = "eth0"

BOLD, DIM, RED, GREEN, YELLOW, RESET = "\033[1m", "\033[2m", "\033[1;31m", "\033[1;32m", "\033[1;33m", "\033[0m"


def paint(text, code, on):
    return f"{code}{text}{RESET}" if on else text


def write_trace(path, header, rows):
    path.write_text(header + "\n" + "".join(f"{t:g},{v:g}\n" for t, v in rows))


def first_set_time(log, timeout=20):
    """t_wall of the first 'set' row a shape/load log writes, or None."""
    end = time.time() + timeout
    while time.time() < end:
        try:
            for row in csv.DictReader(io.StringIO(log.read_text())):
                if row.get("event") == "set":
                    return float(row["t_wall"])
        except OSError:
            pass
        time.sleep(0.2)
    return None


class Tail:
    """Reads the complete rows a growing CSV has gained since the last call."""

    def __init__(self, path):
        self.path, self.pos, self.header, self.buf = path, 0, None, ""

    def rows(self):
        try:
            with open(self.path) as f:
                f.seek(self.pos)
                chunk = f.read()
                self.pos = f.tell()
        except OSError:
            return []
        self.buf += chunk
        lines = self.buf.split("\n")
        self.buf = lines.pop()                       # keep a half-written last line for later
        out = []
        for line in lines:
            if not line.strip():
                continue
            if self.header is None:
                self.header = next(csv.reader([line]))
                continue
            out.append(dict(zip(self.header, next(csv.reader([line])))))
        return out


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--act", choices=["bandwidth", "load"], default="bandwidth")
    ap.add_argument("--controller", choices=["linucb", "swlinucb", "dlinucb", "formula"], default="linucb")
    ap.add_argument("--phases", default="20,60,30", help="seconds per phase (default 20,60,30)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--no-preflight", action="store_true", help=argparse.SUPPRESS)   # testing without hardware
    args = ap.parse_args()
    color = not args.no_color and sys.stdout.isatty()
    p1, p2, p3 = (float(x) for x in args.phases.split(","))
    total = p1 + p2 + p3

    stamp = time.strftime("%Y%m%d_%H%M%S")
    folder = ROOT / "experiments" / "logs" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{stamp}_{args.act}_{args.controller}"
    out, shape_log, load_log = folder / f"{name}.csv", folder / f"shape_{name}.csv", folder / f"load_{name}.csv"
    bw_trace, load_trace = folder / f"{name}_bw.csv", folder / f"{name}_load.csv"

    flags = ["--controller", args.controller]
    if args.act == "bandwidth":
        phases = [(p1, 50.0), (p2, 2.0), (p3, 50.0)]
        write_trace(bw_trace, "t_s,mbps", [(0, 50), (p1, 2), (p1 + p2, 50)])
        title = f"{args.controller}: link 50 -> 2 -> 50 Mbit/s"
        banners = {int(p1): "the link drops to 2 Mbit/s", int(p1 + p2): "the link is back to 50 Mbit/s"}
    else:
        try:                                         # the calibrated E4/E5 bandwidth
            mbps = float((ROOT / "experiments" / "traces" / "flat_device.csv").read_text().split()[1].split(",")[1])
        except (OSError, IndexError, ValueError):
            mbps = 2.16
        phases = [(p1, 0), (p2, 4), (p3, 0)]
        write_trace(bw_trace, "t_s,mbps", [(0, mbps)])
        write_trace(load_trace, "t_s,busy", [(0, 0), (p1, 4), (p1 + p2, 0)])
        if args.controller in ("linucb", "formula"):
            flags.append("--device-context")
        title = f"{args.controller}{' + slowdown' if '--device-context' in flags else ''}: " \
                f"4 busy cores switch on, then off (link at {mbps:g} Mbit/s)"
        banners = {int(p1): "4 busy cores switch ON", int(p1 + p2): "the load is gone"}

    def truth(s):
        edge = 0.0
        for length, value in phases:
            edge += length
            if s < edge:
                return value
        return phases[-1][1]

    if not args.no_preflight:
        from experiments.run_queue import preflight
        preflight()

    procs = []
    print(paint(f"\n  Demo  {title}", BOLD, color))
    print("  Loading the model on the Pi ...", flush=True)
    try:
        client = subprocess.Popen(
            [sys.executable, "-m", "runtime.pi_client", "--duration", str(total + 5), "--run-id", f"demo_{name}",
             "--trace", "demo", "--out", str(out), *flags, "--seed", str(args.seed)],
            stdout=open(folder / f"{name}_client.txt", "w"), stderr=subprocess.STDOUT)
        procs.append(client)
        tail = Tail(out)
        waited = time.time()
        while not out.exists() or out.stat().st_size == 0 or not tail.rows():
            if client.poll() is not None:
                sys.exit(f"pi_client stopped before its first request; see {folder / (name + '_client.txt')}")
            if time.time() - waited > 90:
                sys.exit("No requests after 90 s. Is laptop_server running?")
            time.sleep(0.2)

        procs.append(subprocess.Popen(
            [sys.executable, "-m", "experiments.shape", "--trace", str(bw_trace), "--duration", str(total + 10),
             "--log", str(shape_log)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT))
        if args.act == "load":
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "experiments.load", "--trace", str(load_trace), "--duration", str(total + 10),
                 "--log", str(load_log)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT))
        t0 = first_set_time(load_log if args.act == "load" else shape_log)
        if t0 is None:
            sys.exit("Shaping didn't start (sudo needs a password? run `sudo -v` first).")

        head = (f"  {'time':>5}   {'link' if args.act == 'bandwidth' else 'load':>12}   "
                f"{'controller thinks':>21}   split    latency")
        print("\n" + paint(head, BOLD, color))
        print("  " + "-" * (len(head) - 2))

        buckets, timeline, belief = {}, [], None
        shown = 0
        while shown < int(total):
            for row in tail.rows():
                t = num(row.get("t_wall"))
                if t is None or t < t0:
                    continue
                buckets.setdefault(int(t - t0), []).append(row)
            if time.time() - t0 < shown + 1.3 and client.poll() is None:
                time.sleep(0.1)
                continue
            s, rows = shown, buckets.pop(shown, [])
            shown += 1
            if s in banners:
                print(paint(f"  ---- {banners[s]} ----", BOLD, color))
            if not rows:
                timeline.append(".")
                continue
            ks = Counter(int(float(r["k"])) for r in rows)
            k, n = ks.most_common(1)[0]
            probes = len(rows) - n
            lat = sum(num(r["total_ms"]) or 0 for r in rows) / len(rows)
            timeline.append(str(k))
            real = truth(s)
            if args.act == "bandwidth":
                vals = [num(r.get("bw_est_mbps")) for r in rows]
                belief = next((v for v in reversed(vals) if v), belief)
                stale = belief is not None and (belief > 4 * real or belief < real / 4)
                thinks = f"{belief:6.1f} Mbit/s" if belief else "      -     "
                left = f"{real:5.0f} Mbit/s"
            else:
                vals = [num(r.get("slowdown_est")) for r in rows]
                belief = next((v for v in reversed(vals) if v), belief)
                true_slow = 1.0 if real == 0 else None
                stale = belief is not None and true_slow is not None and belief > 1.6
                thinks = f"Pi {belief:4.1f}x slower" if belief else "        -        "
                left = f"{int(real)} busy cores"
            kcol = GREEN if k == 0 else (YELLOW if k == 5 else DIM)
            bar = "#" * max(1, min(30, round(lat / 10)))
            extra = f"  (+{probes} probe{'s' if probes > 1 else ''})" if probes else ""
            line = (f"  {s:4d}s   {left:>12}   {paint(f'{thinks:>21}', RED if stale else '', color and stale)}"
                    f"   {paint(f'{k:^5}', kcol, color)}   {lat:5.0f} ms  {paint(bar, kcol, color)}{extra}")
            print(line, flush=True)

        print("\n" + paint("  Split chosen each second:", BOLD, color))
        edge = 0
        for length, value in phases:
            seg = "".join(timeline[edge:edge + int(length)])
            label = f"link {value:g} Mbit/s" if args.act == "bandwidth" else f"{int(value)} busy cores"
            print(f"    {label:>14}  ({int(length):3d} s)  {seg}")
            edge += int(length)
        last = timeline[int(p1 + p2):]
        if last:
            k_end = Counter(last).most_common(1)[0][0]
            share = sum(1 for x in last if x == k_end) / len(last)
            what = "the link came back" if args.act == "bandwidth" else "the load went away"
            unit = (f"{belief:.1f} Mbit/s" if args.act == "bandwidth" else f"{belief:.1f}x slower") if belief else "?"
            print(f"\n  After {what}: split {k_end} in {share:.0%} of seconds; the controller's estimate was {unit}.")
        print(f"  Log: {out.relative_to(ROOT)}\n")
    except KeyboardInterrupt:
        print("\n  Stopped.")
    finally:
        for p in reversed(procs):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
        if not args.no_preflight:
            subprocess.run(["sudo", "-n", "tc", "qdisc", "del", "dev", IFACE, "root"], capture_output=True)


if __name__ == "__main__":
    main()
