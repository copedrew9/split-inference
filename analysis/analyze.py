"""Turn E1 and E2 logs into the results table and figures.

From the repo root (laptop, needs pandas and matplotlib):

    python -m analysis.analyze

Reads experiments/logs/e1 and experiments/logs/e2, writes to analysis/out/:
    results_e2.csv / .md   per-controller E2 metrics, mean ± sd over seeds
    results_e1.csv / .md   per-controller E1 metrics
    fig1_latency_around_drop.png
    fig2_recovery.png
    fig3_on_best_split.png
    fig4_cost_of_forgetting.png

The oracle is built from the fixed-split runs: in each phase (before and after
the drop) it is the fixed split with the lowest mean latency. The drop time of
each run is read from its shape log, not assumed.
"""
import argparse
import re
import sys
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
        runs.append(dict(config=m["config"], seed=int(m["seed"]), df=df, drop_wall=drop_wall))
    return runs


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
def e2_metrics(runs, oracle):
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


def fig_latency(runs, oracle, out, ymax=260):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    panels = [("Bandwidth in the context", ["formula", "linucb", "dlinucb", "swlinucb"]),
              ("No context", ["linucb_noctx", "dlinucb_noctx", "swlinucb_noctx"])]
    for ax, (title, configs) in zip(axes, panels):
        style(ax, title)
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
        ax.set_xlabel("Seconds since bandwidth dropped from 50 to 2 Mbit/s", color=MUTED)
    axes[0].text(-19, 70, "Formula planner\nstuck on split 5\nin 2 of 3 runs", fontsize=8.5,
                 color=TEXT, va="bottom")
    axes[0].set_ylabel("Latency per image (ms, 1-s bins, mean of 3 seeds)", color=MUTED)
    fig.suptitle("With bandwidth in its context, plain LinUCB recovers in seconds, "
                 "without forgetting's constant exploration cost",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.text(0.01, 0.01, f"Spikes above {ymax} ms are cut off: they are exploration probes "
             "(trying split 1 at 2 Mbit/s costs about 900 ms).", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 0.95, 1))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_recovery(per_run, out):
    order = ["formula", "linucb", "dlinucb", "swlinucb", "linucb_noctx", "dlinucb_noctx", "swlinucb_noctx"]
    order = [c for c in order if c in set(per_run["config"])]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    style(ax, "Requests needed to recover after the drop (each dot is one seed)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    finite = per_run["recovery_req"].dropna()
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
    ax.set_yticklabels([LABELS[algo(c)] + ("  (no context)" if c.endswith("_noctx") else "") for c in order],
                       color=TEXT, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(-cap * 0.03, cap * 1.05)
    ax.set_xlabel("Requests after the drop until a 50-request average is within 10% of the oracle",
                  color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def fig_on_best(runs, oracle, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    panels = [("Bandwidth in the context", ["formula", "linucb", "dlinucb", "swlinucb"]),
              ("No context", ["linucb_noctx", "dlinucb_noctx", "swlinucb_noctx"])]
    for ax, (title, configs) in zip(axes, panels):
        style(ax, title)
        ax.set_ylim(-3, 103)
        ax.set_xlim(-20, 60)
        ax.axvline(0, color="#9e9e9e", lw=1, ls=(0, (3, 3)))
        items = []
        for c in configs:
            series = []
            for r in runs:
                if r["config"] != c:
                    continue
                t = r["df"]["t_wall"].to_numpy() - r["drop_wall"]
                on = np.where(t < 0, r["df"]["k"] == oracle["before_k"], r["df"]["k"] == oracle["after_k"]).astype(float)
                tmp = dict(config=c, df=pd.DataFrame({"t_wall": r["df"]["t_wall"], "on": on}),
                           drop_wall=r["drop_wall"])
                series.append(tmp)
            x, y = binned(series, c, lambda d: d["on"].to_numpy(), width=2.0)
            if y is None:
                continue
            ax.plot(x, y * 100, color=COLORS[algo(c)], lw=2)
            end = end_point(x, y * 100)
            if end:
                items.append((end[1], LABELS[algo(c)].replace(" LinUCB", ""), COLORS[algo(c)]))
        place_labels(ax, items, 60, min_gap=9)
        ax.set_xlabel("Seconds since bandwidth dropped from 50 to 2 Mbit/s", color=MUTED)
    axes[0].set_ylabel("Requests on the best split (%)", color=MUTED)
    fig.text(0.01, 0.01, "2-second bins, mean of 3 seeds. Best split = the oracle's: split 0 before the drop, "
             "split 5 after.", fontsize=8.5, color=MUTED)
    fig.suptitle("Forgetting keeps exploring even when nothing has changed; without context, "
                 "plain LinUCB never finds the new best split",
                 x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0.04, 0.95, 1))
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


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
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default=str(ROOT / "experiments" / "logs"))
    ap.add_argument("--out", default=str(ROOT / "analysis" / "out"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    e2 = load_runs(Path(args.logs) / "e2")
    oracle2, fixed2 = build_oracle(e2)
    per_run2 = e2_metrics(e2, oracle2)
    sum2 = summarize(per_run2, config_order(set(per_run2["config"])))
    per_run2.to_csv(out / "per_run_e2.csv", index=False)
    sum2.to_csv(out / "results_e2.csv")

    print("E2 fixed splits, mean ms (before / after the drop):")
    print(fixed2.round(1).to_string())
    print(f"Oracle: split {oracle2['before_k']} before ({oracle2['before_ms']:.1f} ms), "
          f"split {oracle2['after_k']} after ({oracle2['after_ms']:.1f} ms)\n")

    cols2 = [("before_ms", "Before: ms"), ("before_on_best", "Before: on best"),
             ("after_ms", "After: ms"), ("after_on_best", "After: on best"),
             ("recovery_req", "Recovery (requests)"), ("recovery_s", "Recovery (s)"),
             ("regret_after_s", "Regret after (s)"), ("accuracy", "Accuracy")]
    md2 = to_markdown(sum2, cols2, [".1f", ".2f", ".1f", ".2f", ".0f", ".1f", ".1f", ".3f"],
                      f"E2: 50 → 2 Mbit/s at 120 s (oracle: split {oracle2['before_k']} at "
                      f"{oracle2['before_ms']:.1f} ms, then split {oracle2['after_k']} at {oracle2['after_ms']:.1f} ms)")
    (out / "results_e2.md").write_text(md2)
    print(md2)

    e1 = load_runs(Path(args.logs) / "e1")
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

    fig_latency(e2, oracle2, out / "fig1_latency_around_drop.png")
    fig_recovery(per_run2, out / "fig2_recovery.png")
    fig_on_best(e2, oracle2, out / "fig3_on_best_split.png")
    print(f"Figures and tables written to {out}")


if __name__ == "__main__":
    main()
