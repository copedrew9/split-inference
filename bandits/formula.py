# formula.py -- the non-learning baseline controller
# AI-assisted code generation for this non-researched baseline controller - this is a controller developed as
# a baseline for comparison with the LinUCB controller, and it does not involve any learning or adaptation to the environment.

"""Formula planner: the non-learning baseline.

Plugs the latest bandwidth estimate into the validated latency model and picks
the split with the lowest predicted latency. It never explores: once it picks
the last split (nothing crosses the cable), the bandwidth estimate stops
updating, so it cannot notice the network recovering. That blind spot is a
property of the baseline, not a bug.

With use_device=True ("formula_dev") it also scales the Pi's part of every
split by the measured compute slowdown (context["slowdown"], from
bandits/device.py). That estimate has the mirror blind spot: on split 0 the Pi
computes nothing, so it stops updating there.
"""
from profiling.model import LatencyModel


class FormulaController:
    def __init__(self, model=None, server_host=None, default_bw=50.0, use_device=False):
        self.model = model or LatencyModel.from_results(server_host=server_host)
        self.default_bw = default_bw           # used until the first bandwidth estimate exists
        self.use_device = use_device
        self.name = "formula_dev" if use_device else "formula"

    def choose(self, context):
        bw = context.get("bw_mbps") or self.default_bw
        if not self.use_device:
            k, _ = self.model.best(bw)
            return int(k)
        s = context.get("slowdown") or 1.0
        preds = []
        for k in range(self.model.n + 1):
            pi, net, srv = self.model.parts(k, bw)
            preds.append(pi * s + net + srv)
        return int(min(range(len(preds)), key=preds.__getitem__))

    def update(self, k, context, latency_ms):
        pass                                   # learns nothing, by design
