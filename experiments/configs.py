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


EXPERIMENTS = {
    # Stable network: sanity check, and where hyperparameters are tuned.
    "e1": dict(trace="experiments/traces/stable.csv", duration=120),
    # The drop: 50 -> low Mbit/s at 120 s, 3 minutes to recover.
    "e2": dict(trace="experiments/traces/step_drop.csv", duration=300),
    "e3": dict(trace="experiments/traces/step_drop.csv", duration=300),
}
