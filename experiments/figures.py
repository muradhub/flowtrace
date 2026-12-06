"""Figures for the README and docs from ``results/*.csv``.

    python -m experiments.figures
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import RESULTS, ROOT
from flowtrace.evaluation import wilson

FIG = ROOT / "docs" / "figures"
DETECTORS = {  # fixed categorical order
    "rules": ("Scenario rules", "#257de0"),
    "isolation_forest": ("Isolation forest", "#f47230"),
    "gbm": ("GBM", "#00b894"),
    "gbm_network": ("GBM + network propagation", "#f2a600"),
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TYPO_LABEL = {
    "structuring": "Structuring", "mule_fan_in": "Mule fan-in", "fan_out": "Fan-out", "cycle": "Round-tripping",
    "scatter_gather": "Scatter-gather", "layering_chain": "Layering chain", "shell_trade": "Shell trade",
    "cash_commingling": "Cash commingling",
}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160,
})


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def capacity_curve(bench: pd.DataFrame) -> None:
    capped = bench[bench["budget"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, label in ((axes[0], "detection_rate", "Schemes detected"),
                              (axes[1], "alert_precision", "Alerts on laundering accounts")):
        for det, (name, color) in DETECTORS.items():
            g = capped[capped["detector"] == det].groupby("budget")[metric]
            m, se = g.mean(), g.std() / np.sqrt(g.count())
            ax.fill_between(m.index, m - 1.96 * se, m + 1.96 * se, color=color, alpha=0.15, lw=0)
            ax.plot(m.index, m.values, color=color, lw=2, marker="o", ms=4, label=name)
        un = bench[(bench["detector"] == "rules") & (bench["budget"] == -1)]
        ax.scatter(un["alerts_per_week"].mean(), un[metric].mean(), marker="D", s=40, color="#257de0",
                   edgecolor="white", lw=1.5, zorder=5)
        ax.annotate("rules,\nevery hit\nalerted", (un["alerts_per_week"].mean(), un[metric].mean()),
                    xytext=(7, 3), textcoords="offset points", fontsize=7.5, color=TEXT, ha="left", va="bottom")
        ax.axvline(30, color=MUTED, lw=0.8, ls="--")
        ax.text(31, 0.02, "team capacity", fontsize=7.5, color=MUTED, rotation=90, va="bottom")
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 30, 50, 80, 120, 300])
        ax.set_xticklabels([10, 20, 30, 50, 80, 120, 300])
        ax.set_xlim(8, 700)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlabel("Alerts per week")
        ax.set_title(label, loc="left", fontsize=10, color=TEXT)
    axes[1].legend(loc="upper right", fontsize=7.5)
    _save(fig, "capacity_curve.png")


def _pooled(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by).agg(detected=("detected", "sum"), schemes=("schemes", "sum")).reset_index()
    ci = [wilson(int(k), int(n)) for k, n in zip(g["detected"], g["schemes"], strict=True)]
    g["rate"] = g["detected"] / g["schemes"]
    g["lo"], g["hi"] = [c[0] for c in ci], [c[1] for c in ci]
    return g


def typology_bars(schemes: pd.DataFrame) -> None:
    df = schemes.assign(detected=schemes["detected"].astype(int), schemes=1)
    g = _pooled(df, ["typology", "detector"])
    order = g[g["detector"] == "rules"].sort_values("rate")["typology"].tolist()
    _grouped(g, order, list(DETECTORS), {k: v for k, v in DETECTORS.items()},
             "Schemes detected at capacity (30 alerts/week), by typology", "typology_detection.png")


def _grouped(g, order, series, style, title, name):
    fig, ax = plt.subplots(figsize=(10, 3.9))
    x = np.arange(len(order))
    width = 0.8 / len(series)
    for i, s in enumerate(series):
        label, color = style[s]
        d = g[g["detector"] == s].set_index("typology").reindex(order)
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, d["rate"], width * 0.88, color=color, label=label, edgecolor="white", lw=0.5)
        ax.errorbar(pos, d["rate"], yerr=[d["rate"] - d["lo"], d["hi"] - d["rate"]], fmt="none", ecolor=MUTED,
                    lw=0.8, capsize=0)
    n = g.groupby("typology")["schemes"].max().reindex(order)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{TYPO_LABEL[t]}\n(n={int(k)})" for t, k in zip(order, n, strict=True)], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.legend(ncol=len(series), loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=8)
    _save(fig, name)


def unseen(gen: pd.DataFrame) -> None:
    g = _pooled(gen, ["typology", "detector"])
    style = {
        "rules": DETECTORS["rules"],
        "isolation_forest": DETECTORS["isolation_forest"],
        "gbm": ("GBM, typology in training labels", DETECTORS["gbm"][1]),
        "gbm_unseen": ("GBM, typology never labelled", "#ee7fac"),
    }
    order = g[g["detector"] == "gbm"].sort_values("rate")["typology"].tolist()
    _grouped(g, order, list(style), style, "Detecting a typology the model was never shown (leave-one-typology-out)",
             "unseen_typologies.png")


def label_bias(lb: pd.DataFrame) -> None:
    names = {"all": "All laundering\n(simulation only)", "random_same_size": "Random schemes,\nsame number",
             "rules_found": "Schemes the rules\nfound (SARs)"}
    colors = {"all": "#257de0", "random_same_size": "#f47230", "rules_found": "#00b894"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    panels = ((axes[0], "detection_rate", "Test schemes detected"),
              (axes[1], "account_recall", "Laundering accounts alerted"),
              (axes[2], "detect_cash_commingling", "Cash commingling schemes detected\n(the rules catch none)"))
    for ax, metric, title in panels:
        means = []
        for i, k in enumerate(names):
            v = lb.loc[lb["labels"] == k, metric].dropna()
            means.append(v.mean())
            ax.bar(i, v.mean(), 0.6, color=colors[k], edgecolor="white")
            ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=10, color=TEXT, zorder=3)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{n}\n{m:.0%}" for n, m in zip(names.values(), means, strict=True)], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    _save(fig, "label_bias.png")


def ablation(ab: pd.DataFrame) -> None:
    base = ab[ab["removed"] == "none"].set_index("seed")
    rows = []
    for fam, g in ab[ab["removed"] != "none"].groupby("removed"):
        g = g.set_index("seed")
        for metric in ("detection_rate", "average_precision"):
            d = g[metric] - base.loc[g.index, metric]
            rows.append({"family": fam, "metric": metric, "mean": d.mean(), "se": d.std() / np.sqrt(len(d))})
    d = pd.DataFrame(rows)
    order = d[d["metric"] == "average_precision"].sort_values("mean", ascending=False)["family"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, metric, title in ((axes[0], "average_precision", "Change in average precision (points)"),
                              (axes[1], "detection_rate", "Change in schemes detected")):
        s = d[d["metric"] == metric].set_index("family").reindex(order)
        y = np.arange(len(order))
        ax.barh(y, s["mean"], 0.6, color="#257de0", edgecolor="white")
        ax.errorbar(s["mean"], y, xerr=1.96 * s["se"], fmt="none", ecolor=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([f"without {f}" for f in order], fontsize=8)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
        ax.grid(axis="y", visible=False)
        ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    axes[0].invert_yaxis()
    _save(fig, "ablation.png")


def main() -> None:
    capacity_curve(pd.read_csv(RESULTS / "e1_benchmark.csv"))
    typology_bars(pd.read_csv(RESULTS / "e1_schemes.csv"))
    unseen(pd.read_csv(RESULTS / "e2_generalisation.csv"))
    label_bias(pd.read_csv(RESULTS / "e3_label_bias.csv"))
    ablation(pd.read_csv(RESULTS / "e4_ablation.csv"))


if __name__ == "__main__":
    main()
