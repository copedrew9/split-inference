# metrics.py -- metrics for comparing controllers such as LinUCB, Fixed, and the thermal rule
# AI-assisted code generation for this non-researched measuring code

"""Metrics for comparing controllers. Used by the simulator now, and by the real analysis later.

Works on plain sequences of per-request latencies (ms), so it doesn't care
whether they came from the simulator or from pi_client's CSVs.
"""
import numpy as np


def regret_ms(latencies, oracle):
    """Total extra latency versus the oracle. `oracle` is a number or one value per request."""
    lat = np.asarray(latencies, dtype=float)
    return float(np.sum(lat - np.broadcast_to(np.asarray(oracle, dtype=float), lat.shape)))


def recovery_requests(latencies, oracle, window=50, tol=0.10):
    """Requests until performance settles near the oracle.

    The first index i such that the mean latency of requests i..i+window-1 is
    within `tol` of the oracle's mean over the same requests. Pass only the
    requests after the change. Returns None if it never gets there.
    """
    lat = np.asarray(latencies, dtype=float)
    orc = np.broadcast_to(np.asarray(oracle, dtype=float), lat.shape)
    if len(lat) < window:
        return None
    kernel = np.ones(window) / window
    lat_mean = np.convolve(lat, kernel, mode="valid")
    orc_mean = np.convolve(orc, kernel, mode="valid")
    ok = np.flatnonzero(lat_mean <= (1 + tol) * orc_mean)
    return int(ok[0]) if len(ok) else None


def share_on(choices, best):
    """Fraction of requests that used the best split (`best` is a number or one value per request)."""
    ch = np.asarray(choices)
    return float(np.mean(ch == np.broadcast_to(np.asarray(best), ch.shape)))
