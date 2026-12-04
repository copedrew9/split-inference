# latency_model.py -- combine the Pi and laptop profiles into the latency model
# AI-assisted code generation for this non-researched latency model code - combines the profiling results from the Raspberry Pi and the laptop to create a latency model that can be used for simulation and analysis.


"""Combine the Pi and laptop profiles into the latency model.

    L(k) = T_pi(blocks 1..k) + quantize time at k + bytes_sent(k) / bandwidth + RTT + T_server(blocks k+1..N)

Run on either machine after both profile CSVs are in profiling/results/:

    python profiling/latency_model.py --server <laptop-hostname>

Prints the latency of every split at each bandwidth, marks the best one, and
checks Monday's gate: does the best split change with bandwidth, and does a
middle split ever win? Also writes profiling/results/latency_model.csv.

Assumptions (state them in the report): batch size 1, median timings, the
laptop's JPEG decode at split 0 and dequantization are not counted, and the
reply carrying the label is negligible.
"""
import argparse
import csv
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "results"


def load(host):
    path = RESULTS / f"profile_{host}.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run profile_stages.py on '{host}' and copy the CSV here.")
    with path.open() as f:
        return sorted(csv.DictReader(f), key=lambda r: int(r["split"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pi", default="grocery-scanner", help="Pi hostname (default grocery-scanner)")
    ap.add_argument("--server", required=True, help="laptop hostname, as in its profile CSV name")
    ap.add_argument("--bandwidths", type=float, nargs="+", default=[2, 10, 50], help="Mbit/s (default 2 10 50)")
    ap.add_argument("--rtt-ms", type=float, default=1.0, help="fixed round-trip overhead per request (default 1 ms)")
    args = ap.parse_args()

    pi, srv = load(args.pi), load(args.server)
    n = len(pi) - 1  # number of blocks; split 0 is the raw input
    names = [r["block"] for r in pi]
    pi_ms = [float(r["median_ms"]) for r in pi]
    quant_ms = [float(r["quant_ms"]) for r in pi]
    srv_ms = [float(r["median_ms"]) for r in srv]
    sent = [int(r["bytes_sent"]) for r in pi]
    pi_pre = float(pi[0].get("pre_ms") or 0)
    srv_pre = float(srv[0].get("pre_ms") or 0)
    srv_deq = [float(r.get("dequant_ms") or 0) for r in srv]

    out_rows, best_by_bw = [], {}
    for bw in args.bandwidths:
        lat = []
        for k in range(n + 1):
            t_pi = sum(pi_ms[1:k + 1]) + quant_ms[k] + (pi_pre if k >= 1 else 0)
            t_net = 0.0 if k == n else sent[k] * 8 / (bw * 1e6) * 1000 + args.rtt_ms
            t_srv = sum(srv_ms[k + 1:]) + (srv_pre if k == 0 else 0) + (srv_deq[k] if 0 < k < n else 0)
            lat.append((t_pi + t_net + t_srv, t_pi, t_net, t_srv))
            out_rows.append({
                "bandwidth_mbps": bw, "split": k, "after": names[k],
                "total_ms": round(lat[-1][0], 2), "pi_ms": round(t_pi, 2),
                "network_ms": round(t_net, 2), "server_ms": round(t_srv, 2),
            })
        best = min(range(n + 1), key=lambda k: lat[k][0])
        best_by_bw[bw] = best

        print(f"\nBandwidth {bw:g} Mbit/s")
        print(f"{'k':>2}  {'after':<10} {'total':>8} {'Pi':>8} {'network':>9} {'server':>8}")
        for k, (tot, tp, tn, ts) in enumerate(lat):
            mark = "  <- best" if k == best else ""
            print(f"{k:>2}  {names[k]:<10} {tot:>8.1f} {tp:>8.1f} {tn:>9.1f} {ts:>8.1f}{mark}")

    with (RESULTS / "latency_model.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    winners = set(best_by_bw.values())
    middle = sorted(k for k in winners if 0 < k < n)
    print("\nGate check")
    print(f"  Best split changes with bandwidth: {'YES' if len(winners) > 1 else 'NO'} "
          f"({', '.join(f'{bw:g} Mbit/s -> k={k}' for bw, k in best_by_bw.items())})")
    print(f"  A middle split wins somewhere:     {'YES (k=' + ', '.join(map(str, middle)) + ')' if middle else 'NO'}")
    if len(winners) == 1:
        print("  -> Nothing for the bandit to adapt to at these bandwidths. Try --bandwidths 1 3 10 30 100.")
    elif not middle:
        print("  -> Fine to move on: raw image vs. all-on-Pi is enough for the recovery finding.")


if __name__ == "__main__":
    main()
