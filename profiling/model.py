# model.py -- the latency model, as importable code
# AI-assisted code generation for this non-researched latency model code - provides a LatencyModel class for use in the formula planner and simulator


"""The latency model, as importable code.

Shared by the formula planner (bandits/formula.py) and the simulator
(experiments/simulate.py), so both use exactly the validated model:

    L(k) = Pi time for blocks 1..k (+ preprocessing if k >= 1) + quantize at k
         + bytes_sent(k) / bandwidth + RTT            (0 at the last split: nothing is sent)
         + laptop time for blocks k+1..N (+ preprocessing at k = 0, + unpacking at 1..N-1)

Reads the profile CSVs written by profiling/profile_stages.py.
"""
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
PI_HOST = "grocery-scanner"


def load_profile(host, results=RESULTS):
    path = Path(results) / f"profile_{host}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run profile_stages.py on '{host}' and commit the CSV.")
    with path.open() as f:
        return sorted(csv.DictReader(f), key=lambda r: int(r["split"]))


def find_server_host(results=RESULTS, pi_host=PI_HOST):
    """The laptop's hostname, if exactly one non-Pi profile exists."""
    hosts = sorted(p.stem[len("profile_"):] for p in Path(results).glob("profile_*.csv")
                   if p.stem != f"profile_{pi_host}")
    if len(hosts) != 1:
        raise ValueError(f"Expected exactly one laptop profile in {results}, found {hosts}. "
                         "Pass the laptop's hostname explicitly (--server-host).")
    return hosts[0]


class LatencyModel:
    def __init__(self, pi_rows, srv_rows, rtt_ms=1.0):
        self.n = len(pi_rows) - 1                      # number of blocks; split 0 = raw input
        self.names = [r["block"] for r in pi_rows]
        self.pi_ms = [float(r["median_ms"]) for r in pi_rows]
        self.quant_ms = [float(r["quant_ms"]) for r in pi_rows]
        self.srv_ms = [float(r["median_ms"]) for r in srv_rows]
        self.sent = [int(r["bytes_sent"]) for r in pi_rows]
        self.pi_pre = float(pi_rows[0].get("pre_ms") or 0)
        self.srv_pre = float(srv_rows[0].get("pre_ms") or 0)
        self.srv_deq = [float(r.get("dequant_ms") or 0) for r in srv_rows]
        self.rtt_ms = rtt_ms

    @classmethod
    def from_results(cls, server_host=None, pi_host=PI_HOST, results=RESULTS, rtt_ms=1.0):
        server_host = server_host or find_server_host(results, pi_host)
        return cls(load_profile(pi_host, results), load_profile(server_host, results), rtt_ms)

    def parts(self, k, bw_mbps):
        """(Pi ms, network ms, laptop ms) for split k at this bandwidth."""
        n = self.n
        t_pi = sum(self.pi_ms[1:k + 1]) + self.quant_ms[k] + (self.pi_pre if k >= 1 else 0.0)
        t_net = 0.0 if k == n else self.sent[k] * 8 / (bw_mbps * 1e6) * 1000 + self.rtt_ms
        t_srv = (sum(self.srv_ms[k + 1:]) + (self.srv_pre if k == 0 else 0.0)
                 + (self.srv_deq[k] if 0 < k < n else 0.0))
        return t_pi, t_net, t_srv

    def total(self, k, bw_mbps):
        return sum(self.parts(k, bw_mbps))

    def predict(self, bw_mbps):
        """Predicted end-to-end ms for every split."""
        return [self.total(k, bw_mbps) for k in range(self.n + 1)]

    def best(self, bw_mbps):
        """(best split, its predicted ms). Ties go to the lowest split."""
        preds = self.predict(bw_mbps)
        k = min(range(len(preds)), key=preds.__getitem__)
        return k, preds[k]
