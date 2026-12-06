"""Investigator case reports: who is in the case, why they were alerted, where the money went."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from flowtrace.features import FeatureSet
from flowtrace.model.detector import Detector
from flowtrace.model.explain import reason_codes


def alert_reasons(det: Detector, fs: FeatureSet, alerts: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """Attach reason codes to an alert table (``account_id, week, ...``)."""
    X = det.design(fs)
    key = fs.frame[["account_id", "week"]].reset_index().merge(alerts[["account_id", "week"]])
    rows = key["index"].to_numpy()
    Xa = X.iloc[rows].reset_index(drop=True)
    contrib = det.contributions(Xa)
    reasons = reason_codes(contrib, Xa, top=top)
    out = alerts.merge(key[["account_id", "week"]].assign(reasons=reasons), on=["account_id", "week"], how="left")
    out["reason_summary"] = out["reasons"].map(
        lambda r: "; ".join(x["label"] for x in r) if isinstance(r, list) else ""
    )
    return out


def case_transactions(tx: pd.DataFrame, accounts: list[int], week: int, days: int = 28) -> pd.DataFrame:
    end = 7 * week + 6
    t = tx[(tx["day"] > end - days) & (tx["day"] <= end) & tx["channel"].isin(["cash", "transfer", "wire"])]
    return t[t["src"].isin(accounts) | t["dst"].isin(accounts)].sort_values("ts")


def draw_case(tx_case: pd.DataFrame, case_accounts: list[int], nodes: pd.DataFrame, n_accounts: int,
              path: str | Path, min_amount: float = 500.0, title: str = "") -> None:
    """Money-flow graph of a case: alerted accounts, their counterparties, edge width by amount."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    t = tx_case[tx_case["amount"] >= min_amount]
    g = t.groupby(["src", "dst"])["amount"].agg(["sum", "count"]).reset_index()
    G = nx.DiGraph()
    for s, d, amt, cnt in g.itertuples(index=False):
        G.add_edge(int(s), int(d), amount=float(amt), count=int(cnt))
    if G.number_of_nodes() == 0:
        return
    kind = nodes.set_index("node_id")["kind"]
    country = nodes.set_index("node_id")["country"]
    pos = _flow_layout(G)
    colors, labels = [], {}
    for n in G.nodes:
        if n in case_accounts:
            colors.append("#c0392b")
            labels[n] = f"A{n}"
        elif n < n_accounts:
            colors.append("#2e86c1")
            labels[n] = f"A{n}"
        else:
            colors.append("#95a5a6")
            k = kind.get(n, "ext")
            labels[n] = k.replace("_", " ") + ("" if country.get(n, "HOME") == "HOME" else f" ({country.get(n)})")
    amounts = np.array([G.edges[e]["amount"] for e in G.edges])
    widths = 0.6 + 4.0 * np.sqrt(amounts / amounts.max())
    fig, ax = plt.subplots(figsize=(9, 7))
    nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color="#7f8c8d", arrows=True, arrowsize=12,
                           connectionstyle="arc3,rad=0.08", alpha=0.8)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=320, linewidths=0.5, edgecolors="white")
    nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=7, verticalalignment="bottom")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", ls="", color=c, label=lbl) for c, lbl in
               (("#c0392b", "alerted account"), ("#2e86c1", "other customer"), ("#95a5a6", "external party"))]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _flow_layout(G) -> dict:
    """Left-to-right layout: where money comes from, who relays it, where it ends up.

    Nodes are layered by the longest path reaching them in the condensation of the graph
    (cycles collapse into one layer), then spread vertically within their layer.
    """
    import networkx as nx

    C = nx.condensation(G)
    layer_of_comp = {}
    for comp in nx.topological_sort(C):
        preds = list(C.predecessors(comp))
        layer_of_comp[comp] = 1 + max((layer_of_comp[p] for p in preds), default=-1)
    layers: dict[int, list] = {}
    for node, comp in C.graph["mapping"].items():
        layers.setdefault(layer_of_comp[comp], []).append(node)
    pos = {}
    for x, nodes_ in layers.items():
        nodes_ = sorted(nodes_)
        for i, n in enumerate(nodes_):
            pos[n] = (float(x), (i - (len(nodes_) - 1) / 2) / max(len(nodes_), 1))
    return pos


def write_case_report(case: pd.DataFrame, tx: pd.DataFrame, accounts: pd.DataFrame, nodes: pd.DataFrame,
                      folder: str | Path, start_date: str) -> Path:
    """Write a Markdown case file and its network figure. ``case`` holds the case's alerts with reasons."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    week = int(case["week"].iloc[0])
    case_id = str(case["case_id"].iloc[0])
    accs = case["account_id"].astype(int).tolist()
    t = case_transactions(tx, accs, week)
    week_end = (pd.Timestamp(start_date) + pd.Timedelta(days=7 * week + 6)).date()
    fig_name = f"case_{case_id}.png"
    draw_case(t, accs, nodes, len(accounts), folder / fig_name, title=f"Case {case_id}: 28 days to {week_end}")

    acc = accounts.set_index("account_id")
    lines = [f"# Case {case_id}", "", f"Monitoring week ending **{week_end}**. {len(accs)} alerted account(s).", ""]
    lines += ["## Alerted accounts", "", "| account | segment | opened | declared turnover / month | score | reasons |",
              "|---|---|---|---|---|---|"]
    for r in case.sort_values("score", ascending=False).itertuples():
        a = acc.loc[r.account_id]
        opened = (pd.Timestamp(start_date) + pd.Timedelta(days=int(a.open_day))).date()
        reasons = "<br>".join(f"**{x['label']}**: {x['text']}" for x in r.reasons)
        lines.append(f"| A{r.account_id} | {a.segment} | {opened} | {a.declared_turnover:,.0f} | {r.score:.3f} | "
                     f"{reasons} |")
    lines += ["", "## Money flow", "", f"![network]({fig_name})", ""]
    inside = t["src"].isin(accs) & t["dst"].isin(accs)
    vol = t.groupby(t["channel"].astype(str))["amount"].agg(["count", "sum"])
    lines += ["| channel | transactions | amount |", "|---|---|---|"]
    lines += [f"| {ch} | {int(c)} | {s:,.0f} |" for ch, (c, s) in vol.iterrows()]
    lines += ["", f"{int(inside.sum())} transaction(s) moved money between alerted accounts.", ""]
    lines += ["## Largest transactions (28 days)", "", "| time | from | to | channel | amount |",
              "|---|---|---|---|---|"]
    kind = nodes.set_index("node_id")["kind"]
    country = nodes.set_index("node_id")["country"]

    def name(n):
        if n < len(accounts):
            return f"A{n}"
        c = country.get(n, "HOME")
        return f"{kind.get(n, 'external')}#{n}" + ("" if c == "HOME" else f" ({c})")

    for r in t.nlargest(15, "amount").sort_values("ts").itertuples():
        lines.append(f"| {r.ts:%Y-%m-%d %H:%M} | {name(r.src)} | {name(r.dst)} | {r.channel} | {r.amount:,.2f} |")
    path = folder / f"case_{case_id}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
