# analyze.py -- turn the E1, E2 and E3 logs into results tables and figures
# AI-assisted code generation for this non-essential logging code

"""Turn the E1, E2 and E3 logs into results tables and figures.

From the repo root (laptop, needs pandas and matplotlib):

    python -m analysis.analyze

Reads experiments/logs/e1, e2, e2b and e3 (whichever exist; e2b is a second
session on the E2 trace), writes to analysis/out/:
    results_summary.md       one row per controller across all experiments (the slide table)
    results_e2.csv / .md     E2 (50 -> 2 Mbit/s) per-controller metrics, mean ± sd over seeds
    results_e2b.csv / .md    E2 repeat, same columns (tables only)
    results_e3.csv / .md     E3 (2 -> 50 Mbit/s), same columns
    results_e1.csv / .md     E1 (stable) per-controller metrics
    per_run_e2.csv, per_run_e3.csv
    fig1_latency_around_drop.png   fig2_recovery.png   fig3_on_best_split.png   (E2)
    fig4_cost_of_forgetting.png                                                 (E1)
    fig5_e3_latency_around_rise.png  fig6_e3_recovery.png  fig7_e3_on_best_split.png  (E3)

The oracle is built from the fixed-split runs in the same experiment: in each
phase (before and after the change) it is the fixed split with the lowest mean
latency. The change time and both rates are read from each run's shape log,
not assumed, so the same code handles a drop or a rise; a warning is printed
if an experiment's bandwidth moved the wrong way. Runs with more than 1% failed
requests are left out, with a warning.
"""
import argparse
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analysis import metrics  # noqa: E402

RUN_RE = re.compile(r"^(?P<config>.+)_s(?P<seed>\d+)\.csv$")

# Fixed categorical order (validated): one colour per algorithm, same in every figure.
COLORS = {"linucb": "#257de0", "dlinucb": "#f47230", "swlinucb": "#00b894", "formula": "#f2a600"}
LABELS = {"linucb": "LinUCB", "dlinucb": "Discounted LinUCB", "swlinucb": "Sliding-window LinUCB",
          "formula": "Formula planner"}
ORACLE_COLOR, TEXT, MUTED, GRID = "#666666", "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- loading
def load_runs(exp_dir):
    """All runs in one experiment folder → list of dicts with the data and its drop time."""
    runs = []
    for path in sorted(Path(exp_dir).glob("*_s*.csv")):
        if path.name.startswith("shape_"):
            continue
        m = RUN_RE.match(path.name)
        if not m:
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue
        shape = pd.read_csv(path.with_name(f"shape_{path.name}"))
        sets = shape[shape["event"] == "set"].reset_index(drop=True)
        drop_wall = float(sets.loc[1, "t_wall"]) if len(sets) > 1 else None
        rates = tuple(float(v) for v in sets["mbps"].iloc[:2])
        runs.append(dict(config=m["config"], seed=int(m["seed"]), df=df, drop_wall=drop_wall, rates=rates))
    return runs


def drop_broken(runs, name, max_fail=0.01):
    """Leave out runs where more than `max_fail` of the requests failed (server down, cable out)."""
    keep = []
    for r in runs:
        share = float((r["df"]["ok"] != 1).mean())
        if share > max_fail:
            print(f"WARNING {name}: leaving out {r['config']}_s{r['seed']} "
                  f"({share:.0%} of {len(r['df'])} requests failed)")
        else:
            keep.append(r)
    return keep


def describe_change(runs):
    """The rates before and after the change (the most common pair across runs) and how to say it."""
    pairs = pd.Series([r["rates"] for r in runs if len(r["rates"]) == 2])
    before, after = pairs.mode().iloc[0]
    up = after > before
    return dict(before_mbps=before, after_mbps=after, word="rose" if up else "dropped",
                noun="rise" if up else "drop", text=f"{'rose' if up else 'dropped'} from {before:g} to {after:g} Mbit/s")


def split_phases(run):
    df = run["df"]
    if run["drop_wall"] is None:
        return df, df.iloc[0:0]
    after = df["t_wall"] >= run["drop_wall"]
    return df[~after], df[after]


def build_oracle(runs):
    """Mean latency of each fixed split per phase, and the best one in each phase."""
    rows = []
    for r in runs:
        if not r["config"].startswith("fixed_k"):
            continue
        before, after = split_phases(r)
        k = int(r["config"][len("fixed_k"):])
        rows.append(dict(k=k, before=before["total_ms"].mean(),
                         after=after["total_ms"].mean() if len(after) else np.nan))
    table = pd.DataFrame(rows).groupby("k").mean()
    oracle = dict(before_ms=table["before"].min(), before_k=int(table["before"].idxmin()))
    if table["after"].notna().any():
        oracle.update(after_ms=table["after"].min(), after_k=int(table["after"].idxmin()))
    return oracle, table


# ---------------------------------------------------------------- metrics
def change_metrics(runs, oracle):
    """Per-run metrics for an experiment with one bandwidth change (E2, E3)."""
    rows = []
    for r in runs:
        before, after = split_phases(r)
        lat_after = after["total_ms"].to_numpy()
        rec = metrics.recovery_requests(lat_after, oracle["after_ms"])
        # seconds from the drop to the start of the first settled 50-request window
        rec_s = float(after["t_wall"].iloc[rec] - r["drop_wall"]) if rec is not None else np.nan
        rows.append(dict(
            config=r["config"], seed=r["seed"],
            before_ms=before["total_ms"].mean(),
            before_on_best=metrics.share_on(before["k"], oracle["before_k"]),
            after_ms=after["total_ms"].mean(),
            after_on_best=metrics.share_on(after["k"], oracle["after_k"]),
            recovery_req=np.nan if rec is None else rec,
            recovery_s=rec_s,
            regret_before_s=metrics.regret_ms(before["total_ms"], oracle["before_ms"]) / 1000,
            regret_after_s=metrics.regret_ms(lat_after, oracle["after_ms"]) / 1000,
            accuracy=r["df"]["correct"].mean(),
            failed=int((r["df"]["ok"] != 1).sum()),
        ))
    return pd.DataFrame(rows)


def e1_metrics(runs, oracle):
    rows = []
    for r in runs:
        df = r["df"]
        rows.append(dict(config=r["config"], seed=r["seed"], mean_ms=df["total_ms"].mean(),
                         regret_ms_per_req=metrics.regret_ms(df["total_ms"], oracle["before_ms"]) / len(df),
                         on_best=metrics.share_on(df["k"], oracle["before_k"]),
                         accuracy=df["correct"].mean(), failed=int((df["ok"] != 1).sum())))
    return pd.DataFrame(rows)


def summarize(per_run, order):
    cols = [c for c in per_run.columns if c not in ("config", "seed")]
    g = per_run.groupby("config")[cols]
    mean, sd, n = g.mean(), g.std(), g.size()
    out = pd.DataFrame(index=[c for c in order if c in mean.index])
    for c in cols:
        out[c] = mean.loc[out.index, c]
        out[c + "_sd"] = sd.loc[out.index, c]
    out["seeds"] = n.loc[out.index]
    never = per_run.groupby("config")["recovery_req"].apply(lambda s: int(s.isna().sum())) \
        if "recovery_req" in per_run else None
    if never is not None:
        out["never_recovered"] = never.loc[out.index]
    return out


def config_order(configs):
    fixed = sorted(c for c in configs if c.startswith("fixed_k"))
    rest = ["formula", "linucb", "dlinucb", "swlinucb", "linucb_noctx", "dlinucb_noctx", "swlinucb_noctx"]
    return fixed + [c for c in rest if c in configs] + sorted(set(configs) - set(fixed) - set(rest))


def to_markdown(summary, cols, fmts, title):
    head = "| Controller | " + " | ".join(h for _, h in cols) + " |"
    lines = [f"### {title}", "", head, "|" + "---|" * (len(cols) + 1)]
    for name, row in summary.iterrows():
        cells = []
        for (c, _), f in zip(cols, fmts):
            v, s = row[c], row.get(c + "_sd", np.nan)
            if pd.isna(v):
                cells.append("never")
                continue
            cell = f"{v:{f}}" + (f" ± {s:{f}}" if pd.notna(s) and s > 0 else "")
            if c == "recovery_req" and row.get("never_recovered", 0):
                cell += f" ({int(row['never_recovered'])} never)"
            cells.append(cell)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- figures
def style(ax, title=None):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=8)


def algo(config):
    return config.replace("_noctx", "")


def binned(runs, config, value, lo=-20, hi=60, width=1.0):
    """Mean of `value(df)` per time bin around the drop, averaged over seeds."""
    edges = np.arange(lo, hi + width, width)
    per_seed = []
    for r in runs:
        if r["config"] != config:
            continue
        t = r["df"]["t_wall"].to_numpy() - r["drop_wall"]
        v = value(r["df"])
        idx = np.digitize(t, edges) - 1
        ok = (idx >= 0) & (idx < len(edges) - 1)
        sums = np.bincount(idx[ok], weights=v[ok], minlength=len(edges) - 1)
        counts = np.bincount(idx[ok], minlength=len(edges) - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            per_seed.append(sums / counts)
    centers = edges[:-1] + width / 2
    return centers, np.nanmean(per_seed, axis=0) if per_seed else None


def end_point(x, y):
    good = ~np.isnan(y)
    return (x[good][-1], y[good][-1]) if good.any() else None


def place_labels(ax, items, x_text, min_gap):
    """Direct labels at the right end of each line, nudged apart so they never overlap.

    items: list of (y_end, text, color). Labels keep their order and sit at least
    `min_gap` (data units) apart, clamped to the axis range.
    """
    lo, hi = ax.get_ylim()
    items = sorted(items, key=lambda it: it[0])
    ys = [min(max(y, lo + min_gap / 2), hi - min_gap / 2) for y, _, _ in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    overflow = ys[-1] - (hi - min_gap / 2) if ys else 0
    if overflow > 0:
        ys = [y - overflow for y in ys]
    for (_, text, color), y in zip(items, ys):
        ax.annotate(text, (x_text, y), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=TEXT, annotation_clip=False,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=1.2))


CTX = ["formula", "linucb", "dlinucb", "swlinucb"]
NOCTX = ["linucb_noctx", "dlinucb_noctx", "swlinucb_noctx"]


def panels_for(runs):
    """One panel for the controllers that see bandwidth, a second only if context-free runs exist."""
    present = {r["config"] for r in runs}
    panels = [("Bandwidth in the context", [c for c in CTX if c in present]),
              ("No context", [c for c in NOCTX if c in present])]
    panels = [p for p in panels if p[1]]
    if len(panels) == 1:
        panels = [(None, panels[0][1])]
    return panels


def display(config):
    return LABELS[algo(config)] + ("  (no context)" if config.endswith("_noctx") else "")


def stuck_on_5(runs, oracle, configs, last_s=30, share=0.9):
    """Runs that sit on split 5 through the end of the phase where split 5 is not the best.

    Returns {config: (stuck, total)} and which phase was checked ("before"/"after"), or
    ({}, None) if split 5 is the best in both phases.
    """
    phase = "before" if oracle["before_k"] != 5 else ("after" if oracle.get("after_k") != 5 else None)
    if phase is None:
        return {}, None
    out = {}
    for c in configs:
        stuck = total = 0
        for r in runs:
            if r["config"] != c:
                continue
            before, after = split_phases(r)
            d = before if phase == "before" else after
            if d.empty:
                continue
            tail = d[d["t_wall"] >= d["t_wall"].iloc[-1] - last_s]
            total += 1
            stuck += int((tail["k"] == 5).mean() >= share)
        if total:
            out[c] = (stuck, total)
    return out, phase


def stuck_note(stuck, narrow):
    """Words for the controllers that never left split 5. `narrow` keeps lines short for the 20-s before region."""
    hits = [(LABELS[algo(c)], n, t) for c, (n, t) in stuck.items() if n]
    if not hits:
        return None
    if narrow:
        names = "\n".join(name for name, _, _ in hits)
        runs = " / ".join(f"{n} of {t}" for _, n, t in hits)
        return f"{names}\nstuck on split 5\nin {runs} runs"
    return "Still on split 5 at the end of the phase\n" + "\n".join(f"{name}: {n} of {t} runs" for name, n, t in hits)


def wrapped(title, fig_width_in):
    return textwrap.fill(title, width=int(fig_width_in * 9.5))


def fig_latency(runs, oracle, change, out, title, ymax=260):
    panels = panels_for(runs)
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels) + (1.5 if len(panels) == 1 else 0), 4.6),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (ptitle, configs) in zip(axes, panels):
        style(ax, ptitle)
        ax.set_ylim(0, ymax)
        ax.set_xlim(-20, 60)
        ax.axvline(0, color="#9e9e9e", lw=1, ls=(0, (3, 3)))
        ax.hlines(oracle["before_ms"], -20, 0, color=ORACLE_COLOR, lw=1.5, ls=(0, (5, 3)))
        ax.hlines(oracle["after_ms"], 0, 60, color=ORACLE_COLOR, lw=1.5, ls=(0, (5, 3)))
        items = [(oracle["after_ms"], "Oracle", ORACLE_COLOR)]
        for c in configs:
            x, y = binned(runs, c, lambda d: d["total_ms"].to_numpy())
            if y is None:
                continue
            ax.plot(x, y, color=COLORS[algo(c)], lw=2, clip_on=True)
            end = end_point(x, y)
            if end:
                items.append((min(end[1], ymax), LABELS[algo(c)].replace(" LinUCB", ""), COLORS[algo(c)]))
        place_labels(ax, items, 60, min_gap=ymax * 0.085)
        ax.set_xlabel(f"Seconds since bandwidth {change['text']}", color=MUTED)

    # Say in words which controllers never left split 5 (the stale-context trap).
    stuck, phase = stuck_on_5(runs, oracle, panels[0][1])
    note = stuck_note(stuck, narrow=(phase == "before"))
    if note:
        ax0 = axes[0]
        if phase == "before":
            ax0.text(-19, 70, note, fontsize=8.5, color=TEXT, va="bottom")
        else:
            ax0.text(2, 0.62 * ymax, note, fontsize=8.5, color=TEXT, va="bottom",
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    axes[0].set_ylabel("Latency per image (ms, 1-s bins, mean of seeds)", color=MUTED)
    fig.suptitle(wrapped(title, fig.get_figwidth()), x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.01, f"Spikes above {ymax} ms are cut off: they are exploration probes of splits "
             "that are slow at the current bandwidth.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 0.93 if len(panels) == 1 else 0.95, 1))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_recovery(per_run, change, out):
    order = [c for c in CTX + NOCTX if c in set(per_run["config"])]
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.5 * len(order)))
    style(ax, f"Requests needed to recover after the {change['noun']} (each dot is one seed)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    finite = per_run.loc[per_run["config"].isin(order), "recovery_req"].dropna()
    cap = max(float(finite.max()) * 1.25, 10) if len(finite) else 10
    for i, c in enumerate(order):
        vals = per_run.loc[per_run["config"] == c, "recovery_req"].to_numpy(dtype=float)
        color = COLORS[algo(c)]
        for j, v in enumerate(vals):
            yj = i + (j - (len(vals) - 1) / 2) * 0.12
            if np.isnan(v):
                ax.scatter(cap, yj, marker=">", s=70, color=color, edgecolor="white", lw=1.5, zorder=3)
            else:
                ax.scatter(v, yj, s=70, color=color, edgecolor="white", lw=1.5, zorder=3)
        if np.isnan(vals).all():
            ax.annotate("never recovered", (cap, i), xytext=(-10, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([display(c) for c in order], color=TEXT, fontsize=10)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(-cap * 0.03, cap * 1.05)
    ax.set_xlabel(f"Requests after the {change['noun']} until a 50-request average is within 10% of the oracle",
                  color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_on_best(runs, oracle, change, out, title):
    panels = panels_for(runs)
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels) + (1.5 if len(panels) == 1 else 0), 4.2),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (ptitle, configs) in zip(axes, panels):
        style(ax, ptitle)
        ax.set_ylim(-3, 103)
        ax.set_xlim(-20, 60)
        ax.axvline(0, color="#9e9e9e", lw=1, ls=(0, (3, 3)))
        items, drawn = [], {}
        for c in configs:
            series = []
            for r in runs:
                if r["config"] != c:
                    continue
                t = r["df"]["t_wall"].to_numpy() - r["drop_wall"]
                on = np.where(t < 0, r["df"]["k"] == oracle["before_k"], r["df"]["k"] == oracle["after_k"]).astype(float)
                series.append(dict(config=c, df=pd.DataFrame({"t_wall": r["df"]["t_wall"], "on": on}),
                                   drop_wall=r["drop_wall"]))
            x, y = binned(series, c, lambda d: d["on"].to_numpy(), width=2.0)
            if y is None:
                continue
            ax.plot(x, y * 100, color=COLORS[algo(c)], lw=2)
            drawn[c] = y * 100
            end = end_point(x, y * 100)
            if end:
                items.append((end[1], LABELS[algo(c)].replace(" LinUCB", ""), COLORS[algo(c)]))
        place_labels(ax, items, 60, min_gap=9)
        ax.set_xlabel(f"Seconds since bandwidth {change['text']}", color=MUTED)
    # Say when two lines sit on top of each other, so a hidden line isn't read as missing.
    names = list(drawn)
    hidden = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
              if np.nanmax(np.abs(drawn[a] - drawn[b])) < 3]
    overlap = "".join(f" {LABELS[algo(a)]} and {LABELS[algo(b)]} overlap exactly." for a, b in hidden)
    axes[0].set_ylabel("Requests on the best split (%)", color=MUTED)
    foot = (f"2-second bins, mean of seeds. Best split = the oracle's: split {oracle['before_k']} "
            f"before the {change['noun']}, split {oracle['after_k']} after.{overlap}")
    foot = textwrap.fill(foot, width=int(fig.get_figwidth() * 15))
    fig.text(0.01, 0.01, foot, fontsize=8.5, color=MUTED, va="bottom")
    fig.suptitle(wrapped(title, fig.get_figwidth()), x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.04 * (foot.count("\n") + 1), 0.93 if len(panels) == 1 else 0.95, 1))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def auto_title(per_run, configs):
    """A title that states what happened, built from the numbers (used until a hand-written one exists)."""
    rec = per_run[per_run["config"].isin(configs)].groupby("config")["recovery_req"]
    recovered = [LABELS[algo(c)] for c in configs if c in rec.groups and rec.get_group(c).notna().all()]
    never = [LABELS[algo(c)] for c in configs if c in rec.groups and rec.get_group(c).isna().all()]
    join = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]
    if recovered and never:
        return f"Only {join(recovered)} found the new best split; {join(never)} never did"
    if never:
        return f"{join(never)} never found the new best split"
    return "Every controller found the new best split"


def fig_cost(summary_e1, oracle_e1, out):
    order = ["formula", "linucb", "dlinucb", "swlinucb", "linucb_noctx", "dlinucb_noctx", "swlinucb_noctx"]
    order = [c for c in order if c in summary_e1.index]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax, "On a stable network (E1), forgetting costs about 5 ms per image")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.axvline(oracle_e1["before_ms"], color=ORACLE_COLOR, lw=1.5, ls=(0, (5, 3)))
    ax.annotate(f"Oracle (split {oracle_e1['before_k']}): {oracle_e1['before_ms']:.1f} ms",
                (oracle_e1["before_ms"], len(order) - 0.4), xytext=(4, 0), textcoords="offset points",
                fontsize=9, color=TEXT, va="center")
    for i, c in enumerate(order):
        v = summary_e1.loc[c, "mean_ms"]
        ax.hlines(i, oracle_e1["before_ms"], v, color=COLORS[algo(c)], lw=2)
        ax.scatter(v, i, s=70, color=COLORS[algo(c)], edgecolor="white", lw=1.5, zorder=3)
        right_of = max(v, oracle_e1["before_ms"])          # keep the label clear of the oracle line
        ax.annotate(f"{v:.1f} ms", (right_of, i), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9.5, color=TEXT)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABELS[algo(c)] + ("  (no context)" if c.endswith("_noctx") else "") for c in order],
                       color=TEXT, fontsize=10)
    ax.invert_yaxis()
    lo = oracle_e1["before_ms"]
    hi = summary_e1.loc[order, "mean_ms"].max()
    ax.set_xlim(lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.25)
    ax.set_xlabel("Mean latency per image (ms)", color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- main
# Hand-written figure titles, checked against the data. An experiment without one gets auto_title().
TITLES = {
    "e2": dict(latency="With bandwidth in its context, plain LinUCB recovers in seconds, "
                       "without forgetting's constant exploration cost",
               on_best="Forgetting keeps exploring even when nothing has changed; without context, "
                       "plain LinUCB never finds the new best split"),
}
# Which way each experiment's bandwidth should move, to catch a run on the wrong trace.
EXPECTED = {"e2": "drop", "e2b": "drop", "e3": "rise"}
NAMES = {"e2": "E2", "e2b": "E2 repeat", "e3": "E3"}
FIGS = {"e2": ("fig1_latency_around_drop.png", "fig2_recovery.png", "fig3_on_best_split.png"),
        "e3": ("fig5_e3_latency_around_rise.png", "fig6_e3_recovery.png", "fig7_e3_on_best_split.png")}
CHANGE_COLS = [("before_ms", "Before: ms"), ("before_on_best", "Before: on best"),
               ("after_ms", "After: ms"), ("after_on_best", "After: on best"),
               ("recovery_req", "Recovery (requests)"), ("recovery_s", "Recovery (s)"),
               ("regret_after_s", "Regret after (s)"), ("accuracy", "Accuracy")]
CHANGE_FMTS = [".1f", ".2f", ".1f", ".2f", ".0f", ".1f", ".1f", ".3f"]


def analyze_change(name, runs, out, figures=True):
    """Tables and figures for one experiment with a bandwidth change. Returns its summary."""
    change = describe_change(runs)
    if EXPECTED.get(name) and EXPECTED[name] != change["noun"]:
        print(f"WARNING {name}: bandwidth {change['text']}, but {name} should be a {EXPECTED[name]}. "
              f"Check its trace in experiments/configs.py; these runs used the wrong one.")
    oracle, fixed = build_oracle(runs)
    per_run = change_metrics(runs, oracle)
    summary = summarize(per_run, config_order(set(per_run["config"])))
    per_run.to_csv(out / f"per_run_{name}.csv", index=False)
    summary.to_csv(out / f"results_{name}.csv")

    ks = ", ".join(str(k) for k in fixed.index)
    print(f"{name.upper()} fixed splits, mean ms (before / after the {change['noun']}):")
    print(fixed.round(1).to_string())
    print(f"Oracle: split {oracle['before_k']} before ({oracle['before_ms']:.1f} ms), "
          f"split {oracle['after_k']} after ({oracle['after_ms']:.1f} ms)\n")
    md = to_markdown(summary, CHANGE_COLS, CHANGE_FMTS,
                     f"{NAMES.get(name, name.upper())}: bandwidth {change['text']} (oracle from fixed splits {ks}: split "
                     f"{oracle['before_k']} at {oracle['before_ms']:.1f} ms, then split {oracle['after_k']} "
                     f"at {oracle['after_ms']:.1f} ms)")
    stuck, phase = stuck_on_5(runs, oracle, [c for c in CTX + NOCTX if c in set(per_run["config"])])
    if phase:
        md += (f"\nStill on split 5 in the last 30 s of the {phase} phase (where split 5 is not best): "
               + ", ".join(f"{c} {n}/{t}" for c, (n, t) in stuck.items()) + "\n")
    (out / f"results_{name}.md").write_text(md)
    print(md)

    if not figures:
        return dict(change=change, oracle=oracle, per_run=per_run, summary=summary)
    titles = TITLES.get(name, {})
    ctx_configs = panels_for(runs)[0][1]
    f_lat, f_rec, f_best = FIGS.get(name, (f"{name}_latency.png", f"{name}_recovery.png", f"{name}_on_best.png"))
    fig_latency(runs, oracle, change, out / f_lat, titles.get("latency") or auto_title(per_run, ctx_configs))
    fig_recovery(per_run, change, out / f_rec)
    fig_on_best(runs, oracle, change, out / f_best, titles.get("on_best") or auto_title(per_run, ctx_configs))
    return dict(change=change, oracle=oracle, per_run=per_run, summary=summary)


def fmt_recovery(per_run, config):
    v = per_run.loc[per_run["config"] == config, "recovery_req"]
    if v.empty:
        return "–"
    never = int(v.isna().sum())
    if never == len(v):
        return f"never ({never}/{len(v)})"
    ok = v.dropna()
    cell = f"{ok.mean():.0f}" + (f" ± {ok.std():.0f}" if len(ok) > 1 else "")
    return cell + (f" ({never} never)" if never else "")


def summary_table(results, e1_summary):
    """One row per controller across experiments: the table for the slides and the paper."""
    configs = [c for c in CTX + NOCTX
               if any(c in set(r["per_run"]["config"]) for r in results.values())
               or (e1_summary is not None and c in e1_summary.index)]
    cols = ["Controller"]
    if e1_summary is not None:
        cols.append("E1 mean ms")
    for name, r in results.items():
        label = NAMES.get(name, name.upper())
        cols += [f"{label} recovery (req)", f"{label} regret after (s)"]
    lines = ["### Summary across experiments", ""]
    lines += [f"{NAMES.get(name, name.upper())}: bandwidth {r['change']['text']}  " for name, r in results.items()]
    lines += ["", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for c in configs:
        cells = [display(c).replace("  ", " ")]
        if e1_summary is not None:
            cells.append(f"{e1_summary.loc[c, 'mean_ms']:.1f}" if c in e1_summary.index else "–")
        for r in results.values():
            cells.append(fmt_recovery(r["per_run"], c))
            s = r["summary"]
            cells.append(f"{s.loc[c, 'regret_after_s']:.1f}" if c in s.index else "–")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default=str(ROOT / "experiments" / "logs"))
    ap.add_argument("--out", default=str(ROOT / "analysis" / "out"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    for name in ("e2", "e2b", "e3"):
        runs = drop_broken(load_runs(Path(args.logs) / name), name)
        if not runs:
            print(f"No {name} logs in {args.logs}; skipping.")
            continue
        # e2b is a second session of E2 (same trace): tables only, the E2 figures stand for both.
        results[name] = analyze_change(name, runs, out, figures=(name != "e2b"))

    sum1 = None
    e1 = drop_broken(load_runs(Path(args.logs) / "e1"), "e1")
    if e1:
        oracle1, _ = build_oracle(e1)
        per_run1 = e1_metrics(e1, oracle1)
        sum1 = summarize(per_run1, config_order(set(per_run1["config"])))
        sum1.to_csv(out / "results_e1.csv")
        md1 = to_markdown(sum1, [("mean_ms", "Mean ms"), ("regret_ms_per_req", "Regret ms/request"),
                                 ("on_best", "On best split"), ("accuracy", "Accuracy")],
                          [".1f", ".2f", ".2f", ".3f"],
                          f"E1: stable 50 Mbit/s (oracle: split {oracle1['before_k']} at {oracle1['before_ms']:.1f} ms)")
        (out / "results_e1.md").write_text(md1)
        print(md1)
        fig_cost(sum1, oracle1, out / "fig4_cost_of_forgetting.png")

    if results:
        table = summary_table(results, sum1)
        (out / "results_summary.md").write_text(table)
        print(table)
    print(f"Figures and tables written to {out}")


if __name__ == "__main__":
    main()
