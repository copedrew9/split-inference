# configs.py -- the controller line-up for each experiment, shared by the simulator and the queue
# AI-assisted code generation for this non-researched configuration code

"""The controller line-up for each experiment, shared by the simulator and the queue.

Tune ALPHA, GAMMA and WINDOW in the simulator on the stable trace (e1) only,
then set them here. Never tune on the drop trace you evaluate on.
"""
ALPHA = 0.5
GAMMA = 0.99
WINDOW = 100


def lineup(alpha=ALPHA, gamma=GAMMA, window=WINDOW, include_noctx=True):
    """List of (name, pi_client flags). Names become file names, so keep them unique."""
    fixed = [(f"fixed_k{k}", ["--controller", "fixed", "--k", str(k)]) for k in range(6)]
    formula = [("formula", ["--controller", "formula"])]
    tuning = ["--alpha", str(alpha)]
    bandits = [
        ("linucb", ["--controller", "linucb", *tuning]),
        ("dlinucb", ["--controller", "dlinucb", "--gamma", str(gamma), *tuning]),
        ("swlinucb", ["--controller", "swlinucb", "--window", str(window), *tuning]),
    ]
    noctx = [(f"{name}_noctx", [*flags, "--no-context"]) for name, flags in bandits] if include_noctx else []
    return fixed + formula + bandits + noctx


def device_lineup(alpha=ALPHA, gamma=GAMMA, window=WINDOW):
    """Line-up for the compute-drift experiments (E4, E5).

    Only splits 0 and 5 ever win on this hardware, so only those two fixed
    splits run (they give the oracle). Each bandwidth-only controller is paired
    with a device-aware one: formula vs formula_dev, linucb vs linucb_dev, plus
    the temperature rule (thermal) and the two forgetting variants.
    """
    tuning = ["--alpha", str(alpha)]
    return [
        ("fixed_k0", ["--controller", "fixed", "--k", "0"]),
        ("fixed_k5", ["--controller", "fixed", "--k", "5"]),
        ("formula", ["--controller", "formula"]),
        ("formula_dev", ["--controller", "formula", "--device-context"]),
        ("linucb", ["--controller", "linucb", *tuning]),
        ("linucb_dev", ["--controller", "linucb", "--device-context", *tuning]),
        ("thermal", ["--controller", "thermal", *tuning]),
        ("dlinucb", ["--controller", "dlinucb", "--gamma", str(gamma), *tuning]),
        ("swlinucb", ["--controller", "swlinucb", "--window", str(window), *tuning]),
    ]


# trace = bandwidth (shape.py). load = background CPU load (load.py), optional.
# lineup = "device" uses device_lineup(); otherwise lineup(). cooldown = seconds between runs.
EXPERIMENTS = {
    # Stable network: sanity check, and where hyperparameters are tuned.
    "e1": dict(trace="experiments/traces/stable.csv", duration=120),
    # The drop: 50 -> low Mbit/s at 120 s, 3 minutes to recover.
    "e2": dict(trace="experiments/traces/step_drop.csv", duration=300),
    # The reverse: 2 -> 50 Mbit/s at 120 s. Tests whether a controller notices an improvement
    # it can't see (on split 5 nothing crosses the cable, so the bandwidth estimate goes stale).
    "e3": dict(trace="experiments/traces/step_up.csv", duration=300),
    # Compute drift. Bandwidth held constant (flat_device.csv, set by calibrate_load.py) where split 5
    # beats split 0 on an idle Pi. E4: 4 busy cores switch on at 120 s, the Pi slows, split 0 wins.
    "e4": dict(trace="experiments/traces/flat_device.csv", load="experiments/traces/load_on.csv",
               duration=240, lineup="device", cooldown=45),
    # E5: the reverse. Load from the start, removed at 120 s. On split 0 the Pi computes
    # nothing, so the slowdown estimate goes stale: the mirror image of E3.
    "e5": dict(trace="experiments/traces/flat_device.csv", load="experiments/traces/load_off.csv",
               duration=240, lineup="device", cooldown=45),
}


def experiment_lineup(name, alpha=ALPHA, gamma=GAMMA, window=WINDOW, include_noctx=True):
    exp = EXPERIMENTS[name]
    if exp.get("lineup") == "device":
        return device_lineup(alpha, gamma, window)
    return lineup(alpha, gamma, window, include_noctx=include_noctx)
