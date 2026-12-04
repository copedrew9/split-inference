# shape.py -- replay a bandwidth trace on the Pi's Ethernet port with tc netem
# AI-assisted code generation for this non-researched shaping code - helps automate the network shaping process


"""Replay a bandwidth trace on the Pi's Ethernet port with tc netem.

Runs on the Pi, alongside runtime.pi_client, and never talks to it. It changes
the speed of the cable on a schedule and logs when each change happened, using
the same wall clock as pi_client, so the two logs can be lined up afterwards.

From the repo root:

    python -m experiments.shape --trace experiments/traces/step_drop.csv

Trace files are CSVs with a header and one row per change, meaning "from this
second on, use this speed":

    t_s,mbps
    0,50
    120,3

Stops after --duration seconds if given, otherwise holds the last speed until
you press Ctrl+C or the process is killed. Either way, the shaping is removed
on the way out.

Use `ssh pi` (Tailscale), not `ssh pi-cable`, while this runs: it throttles the
cable.
"""
import argparse
import csv
import signal
import subprocess
import sys
import time
from pathlib import Path

try:
    import config
    DEFAULT_IFACE = getattr(config, "ETH_IFACE_PI", "eth0")
except ImportError:
    DEFAULT_IFACE = "eth0"

ROOT = Path(__file__).resolve().parent.parent


def load_trace(path):
    """Read (t_s, mbps) pairs, checking the trace makes sense."""
    with open(path, newline="", encoding="utf-8-sig") as f:  # utf-8-sig drops a stray BOM
        lines = [ln for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    reader = csv.DictReader(lines)
    fields = [name.strip() for name in (reader.fieldnames or [])]
    if fields[:2] != ["t_s", "mbps"]:
        sys.exit(f"{path}: the first line must be the header 't_s,mbps', got {reader.fieldnames}")
    reader.fieldnames = fields
    rows = [(float(r["t_s"]), float(r["mbps"])) for r in reader]
    if not rows:
        sys.exit(f"{path}: no rows")
    if rows[0][0] != 0:
        sys.exit(f"{path}: the first row must be at t_s = 0, got {rows[0][0]}")
    times = [t for t, _ in rows]
    if times != sorted(times) or len(set(times)) != len(times):
        sys.exit(f"{path}: t_s must strictly increase")
    if any(mbps <= 0 for _, mbps in rows):
        sys.exit(f"{path}: every mbps must be greater than 0")
    return rows


def set_offloads(iface, on, dry_run):
    """Turn the card's TSO/GSO offloads on or off.

    With them on, the card hands netem large bundled packets that it shapes
    badly: a 50 Mbit/s setting delivered about 35. With them off, the rate
    matches what iperf3 measures. The setting resets on reboot, which is why
    this runs at the start of every shaping run.
    """
    state = "on" if on else "off"
    cmd = ["sudo", "-n", "ethtool", "-K", iface, "tso", state, "gso", state]
    if dry_run:
        print("  [dry run]", " ".join(cmd))
        return True
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  warning: could not turn offloads {state}: {result.stderr.strip()}")
        return False
    return True


def make_tc(iface, dry_run):
    """Return set_rate(mbps) and clear() for this interface."""
    def run(args, check):
        cmd = ["sudo", "-n", "tc", *args]
        if dry_run:
            print("  [dry run]", " ".join(cmd))
            return
        result = subprocess.run(cmd, capture_output=True, text=True)
        if check and result.returncode != 0:
            err = result.stderr.strip()
            hint = ""
            if "unknown" in err.lower():
                hint = "\n  The netem module may not be loaded. Try: sudo modprobe sch_netem"
            raise RuntimeError(f"{' '.join(cmd)} failed: {err}{hint}")

    def set_rate(mbps):
        run(["qdisc", "replace", "dev", iface, "root", "netem", "rate", f"{mbps:g}mbit"], check=True)

    def clear():
        run(["qdisc", "del", "dev", iface, "root"], check=False)  # fine if nothing is applied

    return set_rate, clear


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, help="trace CSV, e.g. experiments/traces/step_drop.csv")
    ap.add_argument("--iface", default=DEFAULT_IFACE, help=f"interface to shape (default {DEFAULT_IFACE})")
    ap.add_argument("--log", default=None, help="where to log changes (default experiments/logs/shape_<trace>_<time>.csv)")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds (default: run until stopped)")
    ap.add_argument("--dry-run", action="store_true", help="print the tc commands instead of running them")
    ap.add_argument("--keep-offloads", action="store_true",
                    help="leave TSO/GSO on (by default they are turned off so netem shapes accurately)")
    args = ap.parse_args()

    trace = load_trace(args.trace)
    trace_name = Path(args.trace).stem
    log_path = Path(args.log) if args.log else (
        ROOT / "experiments" / "logs" / f"shape_{trace_name}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.dry_run and subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
        sys.exit("sudo needs a password here, so tc can't run unattended.\n"
                 "Run `sudo -v` first, or allow tc without a password.")

    # `kill` sends SIGTERM, which skips `finally` by default. Turning it into a
    # normal exit means the cable is never left throttled.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    if not args.keep_offloads and not set_offloads(args.iface, on=False, dry_run=args.dry_run):
        sys.exit("Stopping: with offloads on, the shaped rate comes out about 30% low.\n"
                 "Check that ethtool is installed (sudo apt install ethtool), or rerun with --keep-offloads.")

    set_rate, clear = make_tc(args.iface, args.dry_run)
    f = open(log_path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["t_wall", "t_rel_s", "event", "mbps", "iface", "trace"])

    def log(event, mbps, t_rel):
        writer.writerow([f"{time.time():.3f}", f"{t_rel:.3f}", event, mbps, args.iface, trace_name])
        f.flush()

    start_mono = time.monotonic()
    elapsed = lambda: time.monotonic() - start_mono
    print(f"Shaping {args.iface} from {args.trace}; logging to {log_path}")

    try:
        for t, mbps in trace:
            if args.duration is not None and t >= args.duration:
                break
            wait = t - elapsed()
            if wait > 0:
                time.sleep(wait)
            set_rate(mbps)
            log("set", f"{mbps:g}", elapsed())
            print(f"  t = {elapsed():7.2f} s   {mbps:g} Mbit/s")

        # Hold the last speed until the duration runs out or we're stopped.
        if args.duration is not None:
            remaining = args.duration - elapsed()
            if remaining > 0:
                time.sleep(remaining)
        else:
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        clear()
        if not args.keep_offloads:
            set_offloads(args.iface, on=True, dry_run=args.dry_run)
        log("clear", "", elapsed())
        f.close()
        print(f"  t = {elapsed():7.2f} s   shaping removed")


if __name__ == "__main__":
    main()
