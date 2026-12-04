# calibrate_load.py -- measure what background load does to the Pi, then set up E4/E5 to match
# AI-assisted code generation for this non-researched calibration code

"""Measure what background load does to the Pi, then set up E4/E5 to match. About 2.5 minutes.

Run on the Pi from the repo root, with laptop_server running and nothing else
on the Pi (not during another experiment):

    python -m experiments.calibrate_load

It runs split 5 (all compute on the Pi) for 45 s on an idle Pi, then for 60 s
with every core busy, and reports the slowdown and the temperature rise. Then:

  * Picks the E4/E5 bandwidth so that split 5 beats split 0 on the idle Pi by
    the same ratio that split 0 beats split 5 on the loaded Pi (split 0's cost
    at each bandwidth comes from your E2 fixed_k0 logs). Written to
    experiments/traces/flat_device.csv.
  * Picks the thermal rule's thresholds between the idle and loaded
    temperatures. Written to experiments/thermal_thresholds.json.
  * Prints GO (exit code 0), or NO-GO with the reason (exit code 2).

Commit both files afterwards so the runs are reproducible.
"""
import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def rel(path):
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def col(rows, name):
    return [float(r[name]) for r in rows if r.get(name) not in (None, "")]

OUT = ROOT / "experiments" / "logs" / "calibration"
TRACE = ROOT / "experiments" / "traces" / "flat_device.csv"
THRESHOLDS = ROOT / "experiments" / "thermal_thresholds.json"
E2 = ROOT / "experiments" / "logs" / "e2"


def run_k5(name, seconds, busy):
    out = OUT / f"{name}.csv"
    load = None
    if busy:
        load = subprocess.Popen([sys.executable, "-m", "experiments.load", "--busy", str(busy),
                                 "--duration", str(seconds + 60), "--log", str(OUT / f"load_{name}.csv")],
                                stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        time.sleep(2)
    try:
        subprocess.run([sys.executable, "-m", "runtime.pi_client", "--controller", "fixed", "--k", "5",
                        "--duration", str(seconds), "--run-id", f"calib_{name}", "--trace", "calibration",
                        "--out", str(out)], check=True)
    finally:
        if load:
            load.terminate()
            load.wait(timeout=20)
    return read_rows(out)


def split0_cost():
    """(fixed ms, transfer ms at 2 Mbit/s) for split 0, from the E2 fixed_k0 runs after the drop."""
    fixed, transfer = [], []
    for path in sorted(E2.glob("fixed_k0_s*.csv")):
        sets = [r for r in read_rows(path.with_name(f"shape_{path.name}")) if r["event"] == "set"]
        if len(sets) < 2 or float(sets[1]["mbps"]) != 2:
            continue
        t_drop = float(sets[1]["t_wall"])
        for r in read_rows(path):
            if float(r["t_wall"]) >= t_drop and r["ok"] == "1":
                fixed.append(float(r["total_ms"]) - float(r["transfer_ms"]))
                transfer.append(float(r["transfer_ms"]))
    if not fixed:
        sys.exit(f"No E2 fixed_k0 logs at 2 Mbit/s in {E2}; can't work out split 0's cost per bandwidth.")
    return statistics.median(fixed), statistics.median(transfer)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--busy", type=int, default=4, help="busy cores for the loaded run (default 4, as in E4/E5)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    print("1/2  split 5 on an idle Pi, 45 s ...", flush=True)
    idle = run_k5("idle", 45, 0)
    print(f"2/2  split 5 with {args.busy} busy cores, 60 s ...", flush=True)
    loaded = run_k5("loaded", 60, args.busy)

    ok_i = [r for r in idle if r["ok"] == "1"]
    ok_l = [r for r in loaded if r["ok"] == "1"]
    if not ok_i or not ok_l:
        sys.exit("No successful requests; is laptop_server running?")
    t5_idle, t5_load = statistics.median(col(ok_i, "total_ms")), statistics.median(col(ok_l, "total_ms"))
    slow = t5_load / t5_idle
    temps_i, temps_l = col(idle, "cpu_temp_c"), col(loaded, "cpu_temp_c")
    temp_idle = statistics.median(temps_i[-max(1, len(temps_i) // 3):])
    temp_load = statistics.median(temps_l[-max(1, len(temps_l) // 4):])
    rise = temp_load - temp_idle

    fixed0, transfer2 = split0_cost()
    # Split 0 at bandwidth b costs fixed0 + transfer2 * 2 / b. Pick b so split 0 sits at the
    # geometric mean of the two split-5 times: each phase's winner then wins by the same ratio.
    target = math.sqrt(t5_idle * t5_load)
    bw = None if target <= fixed0 else transfer2 * 2 / (target - fixed0)
    margin = math.sqrt(slow) - 1

    print()
    print(f"Split 5, idle:    {t5_idle:6.1f} ms   CPU {temp_idle:.1f} °C")
    print(f"Split 5, loaded:  {t5_load:6.1f} ms   CPU {temp_load:.1f} °C   ({slow:.2f}x slower, +{rise:.1f} °C)")
    print(f"Split 0 (from E2): {fixed0:.1f} ms + {transfer2:.1f} ms of transfer at 2 Mbit/s")

    problems = []
    if slow < 1.25:
        problems.append(f"the load only slows split 5 by {slow:.2f}x; the best split would barely change. "
                        "Don't run E4/E5 as set up.")
    if bw is not None and not 1.0 <= bw <= 10.0:
        problems.append(f"the balanced bandwidth comes out at {bw:.2f} Mbit/s, outside 1-10 Mbit/s.")
    if bw is None:
        problems.append("split 0's fixed cost alone is above the target; no bandwidth balances the phases.")

    if not problems:
        bw = round(bw, 2)
        TRACE.write_text(f"t_s,mbps\n0,{bw:g}\n")
        print(f"\nE4/E5 bandwidth: {bw:g} Mbit/s (written to {rel(TRACE)}). "
              f"Expected split 0 there: {fixed0 + transfer2 * 2 / bw:.0f} ms, "
              f"so each phase's best split should win by about {margin:.0%}.")

    # Thermal rule: trip partway up the rise, reset a bit above idle. Never closer than 2.5 °C
    # to the idle temperature, so normal wobble on an idle Pi doesn't trip it.
    hot = round(temp_idle + max(2.5, 0.5 * rise), 1)
    cool = round(temp_idle + max(1.0, 0.2 * rise), 1)
    if cool >= hot - 1:
        cool = round(hot - 1.5, 1)
    THRESHOLDS.write_text(json.dumps(dict(hot_c=hot, cool_c=cool, temp_idle_c=round(temp_idle, 1),
                                          temp_loaded_c=round(temp_load, 1), measured=time.strftime("%Y-%m-%d %H:%M")),
                                     indent=2) + "\n")
    print(f"Thermal rule: offload at {hot:g} °C, back at {cool:g} °C (written to {rel(THRESHOLDS)}).")
    if rise < 4:
        print(f"  Note: the Pi only warmed {rise:.1f} °C in 60 s, so the thermal rule may fire late or never. "
              "That's a result too (temperature lags the slowdown); keep it in the line-up.")

    print("\n" + ("GO" if not problems else "NO-GO: " + " ".join(problems)))
    sys.exit(0 if not problems else 2)          # overnight.sh skips E4/E5 on NO-GO


if __name__ == "__main__":
    main()
