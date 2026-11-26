"""Formula planner: the non-learning baseline.

Plugs the latest bandwidth estimate into the validated latency model and picks
the split with the lowest predicted latency. It never explores: once it picks
the last split (nothing crosses the cable), the bandwidth estimate stops
updating, so it cannot notice the network recovering. That blind spot is a
property of the baseline, not a bug.
"""
from profiling.model import LatencyModel


class FormulaController:
    def __init__(self, model=None, server_host=None, default_bw=50.0):
        self.model = model or LatencyModel.from_results(server_host=server_host)
        self.default_bw = default_bw           # used until the first bandwidth estimate exists
        self.name = "formula"

    def choose(self, context):
        bw = context.get("bw_mbps") or self.default_bw
        k, _ = self.model.best(bw)
        return int(k)

    def update(self, k, context, latency_ms):
        pass                                   # learns nothing, by design
