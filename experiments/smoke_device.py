# smoke_device.py -- quick check that the new controllers run on the Pi, before a long unattended night
# AI-assisted code generation for this non-researched smoke test code - ensures that the new controllers run correctly on the Raspberry Pi before starting a long unattended experiment


"""Quick check that the new controllers run on the Pi, before a long unattended night. ~1 minute.

Runs pi_client for 12 s each as linucb_dev, formula_dev and thermal, and
checks that each exits cleanly, logs requests without failures, and that
the compute-slowdown estimate reaches the log. Needs laptop_server running.

    python -m experiments.smoke_device        # exit code 0 = fine, 1 = something to fix
"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

CHECKS = [
    ("linucb_dev", ["--controller", "linucb", "--device-context"]),
    ("formula_dev", ["--controller", "formula", "--device-context"]),
    ("thermal", ["--controller", "thermal"]),
]


def numbers(rows, col):
    out = []
    for r in rows:
        v = r.get(col)
        if v not in (None, "", "None", "nan"):
            out.append(float(v))
    return out


def main():
    tmp = Path(tempfile.mkdtemp(prefix="smoke_"))
    problems = []
    for name, flags in CHECKS:
        out = tmp / f"{name}.csv"
        print(f"  {name} ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "runtime.pi_client", "--duration", "12",
                            "--run-id", f"smoke_{name}", "--trace", "smoke", "--out", str(out), *flags])
        if r.returncode != 0:
            problems.append(f"{name}: pi_client exited with code {r.returncode} (error printed above)")
            continue
        rows = list(csv.DictReader(open(out))) if out.exists() else []
        if len(rows) < 20:
            problems.append(f"{name}: only {len(rows)} requests logged")
            continue
        failed = sum(r.get("ok") != "1" for r in rows)
        if failed:
            problems.append(f"{name}: {failed} of {len(rows)} requests failed (is laptop_server running?)")
        splits = sorted({r["k"] for r in rows})
        if "slowdown_est" not in rows[0]:
            problems.append(f"{name}: the log has no slowdown_est column (pi_client edit missing?)")
            continue
        slow = numbers(rows, "slowdown_est")
        # linucb_dev explores every split early, so it must have measured the slowdown.
        # formula_dev on an unshaped cable sits on split 0, where nothing can be measured: fine.
        if name == "linucb_dev" and not slow:
            problems.append("linucb_dev: slowdown_est is always empty, so ComputeMonitor isn't being "
                            "updated (check monitor.update(k, pi_ms, ok) after each request)")
        temps = numbers(rows, "cpu_temp_c")
        print(f"    {len(rows)} requests, splits {splits}, "
              + (f"slowdown {min(slow):.2f}-{max(slow):.2f}, " if slow else "slowdown not measured, ")
              + (f"temp {min(temps):.1f}-{max(temps):.1f} °C" if temps else "no temperature logged"))
        if not temps:
            problems.append(f"{name}: no cpu_temp_c values, so the thermal rule has nothing to read")

    print("\nSMOKE OK" if not problems else "\nSMOKE FAILED:\n  " + "\n  ".join(problems))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
