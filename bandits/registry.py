# registry.py -- one place that turns command-line flags into a controller object
# AI-assisted code generation for this non-researched controller registry code

"""One place that turns command-line flags into a controller object.

Used by runtime/pi_client.py, experiments/simulate.py and (through pi_client)
experiments/run_queue.py, so all three build controllers the same way.

    ap = argparse.ArgumentParser()
    add_controller_args(ap)
    args = ap.parse_args()
    controller = make_controller(args)
"""
CONTROLLERS = ("fixed", "formula", "linucb", "dlinucb", "swlinucb", "thermal")


def add_controller_args(ap):
    g = ap.add_argument_group("controller")
    g.add_argument("--controller", choices=CONTROLLERS, default="fixed", help="which controller picks the split")
    g.add_argument("--k", type=int, default=2, choices=range(6), metavar="{0..5}", help="split for --controller fixed")
    g.add_argument("--alpha", type=float, default=0.5, help="LinUCB exploration weight")
    g.add_argument("--gamma", type=float, default=0.99, help="discount for dlinucb")
    g.add_argument("--window", type=int, default=100, help="window size for swlinucb")
    g.add_argument("--seed", type=int, default=0, help="random seed for tie-breaking")
    g.add_argument("--no-context", action="store_true", help="LinUCB variants ignore bandwidth (constant feature only)")
    g.add_argument("--device-context", action="store_true",
                   help="formula/LinUCB also use the measured compute slowdown (context['slowdown'])")
    g.add_argument("--hot-c", type=float, default=None,
                   help="thermal: offload at or above this °C (default: experiments/thermal_thresholds.json, else 62)")
    g.add_argument("--cool-c", type=float, default=None,
                   help="thermal: back to LinUCB at or below this °C (default: the json, else 58)")
    g.add_argument("--server-host", default=None,
                   help="laptop hostname in profiling/results/, for --controller formula (auto-detected if only one)")
    return g


def make_controller(args, model=None):
    """Build the controller the flags describe. `model` lets the simulator share one LatencyModel."""
    c = args.controller
    device = getattr(args, "device_context", False)
    if c == "fixed":
        from bandits.fixed import FixedController
        ctrl = FixedController(args.k)
        ctrl.name = f"fixed_k{args.k}"
        return ctrl
    if c == "formula":
        from bandits.formula import FormulaController
        return FormulaController(model=model, server_host=args.server_host, use_device=device)

    from bandits.linucb import LinUCBController, SWLinUCBController
    common = dict(alpha=args.alpha, seed=args.seed, use_context=not args.no_context)
    if device:
        common["use_device"] = True        # only passed when asked, so older linucb.py still works
    if c == "linucb":
        return LinUCBController(**common)
    if c == "dlinucb":
        return LinUCBController(discounted=True, gamma=args.gamma, **common)
    if c == "swlinucb":
        return SWLinUCBController(window=args.window, **common)
    if c == "thermal":
        from bandits.device import ThermalGuardController
        return ThermalGuardController(LinUCBController(**common), hot_c=args.hot_c, cool_c=args.cool_c)
    raise ValueError(f"unknown controller {c!r}")
