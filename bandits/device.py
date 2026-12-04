# device.py
# This file implements the device-side context for the split inference system, which runs on the Raspberry Pi and monitors the compute performance and temperature of the device. 

# NOTE: Helper file - AI-assisted code generation

"""Device-side context: how fast the Pi is computing right now, and a temperature rule.

ComputeMonitor is the compute counterpart of the bandwidth estimate in
pi_client. It compares each request's measured Pi time with the profiled Pi
time for that split:

    slowdown = measured Pi ms / profiled Pi ms     (1.0 = as fast as when profiled)

and reports the median of the last few, so one slow request can't swing it.
Background load and thermal throttling both show up as slowdown > 1.

It has the mirror image of the bandwidth estimate's blind spot. Bandwidth can
only be measured when bytes cross the cable (splits 0-4), so it goes stale on
split 5. Compute speed can only be measured when the Pi runs model blocks
(splits 1-5), so it goes stale on split 0.

ThermalGuardController is the rudimentary temperature-aware controller: a
fixed rule on top of LinUCB that offloads everything (split 0) while the Pi
is hot. Temperature is observable on every split, but it lags: it rises only
after the slowdown has started.
"""
import json
from collections import deque
from pathlib import Path

import numpy as np

from profiling.model import LatencyModel

THRESHOLDS = Path(__file__).resolve().parent.parent / "experiments" / "thermal_thresholds.json"


class ComputeMonitor:
    def __init__(self, model=None, server_host=None, window=5, min_ms=2.0):
        self.model = model or LatencyModel.from_results(server_host=server_host)
        # Profiled Pi time per split; bandwidth doesn't affect the Pi part.
        self.expected = [self.model.parts(k, 50.0)[0] for k in range(self.model.n + 1)]
        self.min_ms = min_ms
        self.recent = deque(maxlen=window)

    @property
    def slowdown(self):
        """Median ratio over the last few requests, or None before the first measurement."""
        return float(np.median(self.recent)) if self.recent else None

    def update(self, k, pi_ms, ok=True):
        """Call after every request. Ignores failed requests and splits with no Pi compute."""
        if ok and pi_ms and self.expected[k] >= self.min_ms:
            self.recent.append(float(pi_ms) / self.expected[k])


def load_thresholds(default=(62.0, 58.0)):
    """(hot, cool) in °C from experiments/thermal_thresholds.json (written by calibrate_load.py)."""
    try:
        d = json.loads(THRESHOLDS.read_text())
        return float(d["hot_c"]), float(d["cool_c"])
    except (OSError, ValueError, KeyError):
        return default


class ThermalGuardController:
    """Offload everything while the Pi is hot; otherwise let the base controller choose.

    Hot at or above hot_c; back to normal at or below cool_c (the gap stops it
    flapping). The base controller still learns from every request.
    """

    def __init__(self, base, hot_c=None, cool_c=None):
        default_hot, default_cool = load_thresholds()
        self.base = base
        self.hot_c = default_hot if hot_c is None else hot_c
        self.cool_c = default_cool if cool_c is None else cool_c
        if self.cool_c >= self.hot_c:
            raise ValueError(f"cool_c ({self.cool_c}) must be below hot_c ({self.hot_c})")
        self.hot = False
        self.name = f"thermal{self.hot_c:g}-{self.cool_c:g}_{base.name}"

    def choose(self, context):
        t = context.get("temp_c")
        if t is not None:
            if t >= self.hot_c:
                self.hot = True
            elif t <= self.cool_c:
                self.hot = False
        return 0 if self.hot else self.base.choose(context)

    def update(self, k, context, latency_ms):
        self.base.update(k, context, latency_ms)
