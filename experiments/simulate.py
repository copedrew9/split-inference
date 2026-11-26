"""Offline simulator: try the controllers against the validated latency model.

No Pi, no network. Each simulated request costs what the latency model
predicts at the true bandwidth, plus random noise; the controller only ever
sees the latency it got and a bandwidth estimate, exactly as on the Pi.
Bandwidth follows the same trace files as shape.py, on simulated time.

Runs on either machine, from the repo root, in a minute or two:

    python -m experiments.simulate --experiment e1 --runs 3            # stable: tune here
    python -m experiments.simulate --experiment e1 --runs 3 --alpha 0.1
    python -m experiments.simulate --experiment e2 --runs 3            # the drop: preview E2

It's a preview, not a result: the noise is made up and the model is a
simplification. Report Pi measurements, not these numbers.
"""
import argparse
import csv
import statistics
from pathlib import Path

import numpy as np

from analysis import metrics
from bandits.registry import add_controller_args, make_controller
from experiments.configs import ALPHA, EXPERIMENTS, GAMMA, WINDOW, lineup
from experiments.shape import load_trace
from profiling.model import LatencyModel


def rate_at(trace, t):
    """Bandwidth (Mbit/s) in effect at time t: the last trace row at or before t."""
    rate = trace[0][1]
    for t_s, mbps in trace:
        if t_s <= t:
            rate = mbps
        else:
            break
    return rate


def controller_args(flags, seed, server_host):
    ap = argparse.ArgumentParser()
    add_controller_args(ap)
    args = ap.parse_args([*flags, "--seed", str(seed)])
    args.server_host = server_host or args.server_host
    return args


def simulate_run(ctrl, model, trace, duration, noise, rng):
    """One run. Returns a list of per-request dicts."""
    rows, t, bw_est, i = [], 0.0, None, 0
    while t < duration:
        bw = rate_at(trace, t)
        context = {"bw_mbps": bw_est, "cpu_mhz": None}
        k = ctrl.choose(context)
        pi_ms, net_ms, srv_ms = (v * float(np.exp(noise * rng.standard_normal())) for v in model.parts(k, bw))
        total = pi_ms + net_ms + srv_ms
        if k < model.n and net_ms > 0:
            bw_est = model.sent[k] * 8 / (net_ms * 1000)       # same estimate pi_client makes
        ctrl.update(k, context, total)
        best_k, best_ms = model.best(bw)
        rows.append(dict(i=i, t_s=t, bw_mbps=bw, k=k, total_ms=total, oracle_k=best_k, oracle_ms=best_ms))
        t += total / 1000.0
        i += 1
    return rows


def summarize(rows, drop_t):
    lat = [r["total_ms"] for r in rows]
    orc = [r["oracle_ms"] for r in rows]
    ks = [r["k"] for r in rows]
    oks = [r["oracle_k"] for r in rows]
    if drop_t is None:
        return dict(n=len(rows), mean_ms=statistics.mean(lat),
                    regret_per_req=metrics.regret_ms(lat, orc) / len(rows),
                    on_best=metrics.share_on(ks, oks))
    cut = next((r["i"] for r in rows if r["t_s"] >= drop_t), len(rows))
    return dict(n=len(rows),
                before_ms=statistics.mean(lat[:cut]) if cut else float("nan"),
                before_on_best=metrics.share_on(ks[:cut], oks[:cut]) if cut else float("nan"),
                after_ms=statistics.mean(lat[cut:]) if cut < len(rows) else float("nan"),
                recovery=metrics.recovery_requests(lat[cut:], orc[cut:]),
                regret_after_s=metrics.regret_ms(lat[cut:], orc[cut:]) / 1000)


def fmt(values, spec=".1f"):
    vals = [v for v in values if v is not None]
    if len(vals) < len(values):
        return "never" if not vals else f"{statistics.mean(vals):{spec}} ({len(values) - len(vals)} never)"
    if len(vals) == 1:
        return f"{vals[0]:{spec}}"
    return f"{statistics.mean(vals):{spec}} ± {statistics.stdev(vals):{spec}}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="e2")
    ap.add_argument("--runs", type=int, default=3, help="seeds per controller (default 3)")
    ap.add_argument("--duration", type=float, default=None, help="simulated seconds (default: the experiment's)")
    ap.add_argument("--trace", default=None, help="override the experiment's trace file")
    ap.add_argument("--noise", type=float, default=0.05, help="multiplicative noise per part (default 0.05 = 5%%)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--no-noctx", action="store_true", help="skip the context-free LinUCB variants")
    ap.add_argument("--only", default=None, help="comma-separated controller names to run, e.g. linucb,swlinucb")
    ap.add_argument("--server-host", default=None, help="laptop hostname in profiling/results/ (auto if only one)")
    ap.add_argument("--out-dir", default=None, help="also write each run's requests as CSV here")
    args = ap.parse_args()

    exp = EXPERIMENTS[args.experiment]
    trace_path = args.trace or exp["trace"]
    trace = load_trace(trace_path)
    duration = args.duration or exp["duration"]
    drop_t = trace[1][0] if len(trace) > 1 else None
    model = LatencyModel.from_results(server_host=args.server_host)

    configs = lineup(args.alpha, args.gamma, args.window, include_noctx=not args.no_noctx)
    if args.only:
        wanted = set(args.only.split(","))
        configs = [c for c in configs if c[0] in wanted]

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{args.experiment}: {trace_path}, {duration:g} s, {args.runs} runs each, noise {args.noise:.0%}"
          + (f", change at {drop_t:g} s" if drop_t is not None else ""))
    print(f"alpha {args.alpha}, gamma {args.gamma}, window {args.window}\n")

    results = {}
    for name, flags in configs:
        per_seed = []
        for seed in range(args.runs):
            ctrl = make_controller(controller_args(flags, seed, args.server_host), model=model)
            rows = simulate_run(ctrl, model, trace, duration, args.noise, np.random.default_rng(1000 + seed))
            per_seed.append(summarize(rows, drop_t))
            if out_dir:
                with open(out_dir / f"{name}_s{seed}.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
        results[name] = per_seed
        print(f"  done: {name}")

    print()
    if drop_t is None:
        print(f"{'controller':<16} {'requests':>9} {'mean ms':>14} {'regret ms/req':>15} {'on best split':>15}")
        for name, s in results.items():
            print(f"{name:<16} {fmt([x['n'] for x in s], '.0f'):>9} {fmt([x['mean_ms'] for x in s]):>14} "
                  f"{fmt([x['regret_per_req'] for x in s], '.2f'):>15} {fmt([x['on_best'] for x in s], '.2f'):>15}")
    else:
        print(f"{'controller':<16} {'before ms':>14} {'before on best':>15} {'after ms':>14} "
              f"{'recovery (req)':>18} {'regret after (s)':>17}")
        for name, s in results.items():
            print(f"{name:<16} {fmt([x['before_ms'] for x in s]):>14} {fmt([x['before_on_best'] for x in s], '.2f'):>15} "
                  f"{fmt([x['after_ms'] for x in s]):>14} {fmt([x['recovery'] for x in s], '.0f'):>18} "
                  f"{fmt([x['regret_after_s'] for x in s], '.2f'):>17}")
        print("\nrecovery = requests after the change until a 50-request average is within 10% of the oracle")


if __name__ == "__main__":
    main()
