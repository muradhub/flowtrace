"""Transaction-network features.

Laundering is a property of a group of accounts more than of any single one: a mule looks
like a student who receives and forwards some money, until you see that eight such
students received money from the same company on the same day and all forwarded it to the
same new account. These features look one or two hops out:

* temporal cycles: money that returns to where it started, hop by hop forward in time,
  each hop a little smaller than the last (the fee kept by each participant);
* scatter-gather: one source splitting money over several intermediates that pass it on
  to the same destination within days;
* neighbourhood aggregates: how the account's counterparties behave, and (second stage)
  how risky the model thinks they are.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

HUB_KINDS = ("merchant", "card_acquirer", "utility", "tax_authority", "bank_fees", "mortgage_lender", "cash_desk")


def money_edges(tx: pd.DataFrame, nodes: pd.DataFrame, min_amount: float = 1000.0) -> pd.DataFrame:
    """Transfers and wires above ``min_amount`` between nodes that can pass money on."""
    hub = nodes.loc[nodes["kind"].isin(HUB_KINDS), "node_id"].to_numpy()
    e = tx[tx["channel"].isin(["transfer", "wire"]) & (tx["amount"] >= min_amount)]
    e = e[~e["src"].isin(hub) & ~e["dst"].isin(hub)]
    return e[["src", "dst", "day", "amount"]].reset_index(drop=True)


# ---------------------------------------------------------------------- temporal cycles


def temporal_cycles(
    edges: pd.DataFrame,
    max_len: int = 6,
    max_gap: int = 7,
    ratio: tuple[float, float] = (0.75, 1.02),
) -> list[tuple[tuple[int, ...], int, int]]:
    """Find time-respecting cycles: ``(nodes, first_day, last_day)``.

    A cycle ``u -> v -> ... -> u`` qualifies when every hop happens no earlier than the
    previous one and at most ``max_gap`` days later, and carries between ``ratio[0]`` and
    ``ratio[1]`` times the previous hop's amount. Because the hops are ordered in time,
    each cycle instance is found exactly once, from its first edge.
    """
    src = edges["src"].to_numpy()
    dst = edges["dst"].to_numpy()
    day = edges["day"].to_numpy()
    amt = edges["amount"].to_numpy()
    order = np.lexsort((day, src))
    s_src, s_dst, s_day, s_amt = src[order], dst[order], day[order], amt[order]
    starts = np.searchsorted(s_src, np.unique(s_src))
    bounds = dict(zip(np.unique(s_src).tolist(), zip(starts.tolist(), np.r_[starts[1:], len(s_src)].tolist(),
                                                     strict=True), strict=True))
    lo, hi = ratio
    cycles = []

    def nexts(node, t, m):
        b = bounds.get(node)
        if b is None:
            return ()
        a, z = b
        i = a + np.searchsorted(s_day[a:z], t, side="left")
        j = a + np.searchsorted(s_day[a:z], t + max_gap, side="right")
        if i >= j:
            return ()
        sel = np.arange(i, j)
        sel = sel[(s_amt[sel] >= lo * m) & (s_amt[sel] <= hi * m)]
        return sel

    for k in range(len(s_src)):
        u, v = int(s_src[k]), int(s_dst[k])
        if u == v or v not in bounds:
            continue
        stack = [(v, int(s_day[k]), float(s_amt[k]), (u, v))]
        while stack:
            node, t, m, path = stack.pop()
            for e in nexts(node, t, m):
                y = int(s_dst[e])
                if y == u:
                    cycles.append((path, int(s_day[k]), int(s_day[e])))
                elif y not in path and len(path) < max_len:
                    stack.append((y, int(s_day[e]), float(s_amt[e]), (*path, y)))
    return cycles


def cycle_counts(cycles, n_accounts: int, n_weeks: int, window_weeks: int = 4) -> np.ndarray:
    """Number of cycles through each internal account that closed in the trailing window."""
    per_week = np.zeros((n_accounts, n_weeks), dtype=np.float32)
    for path, _, end in cycles:
        w = end // 7
        if w >= n_weeks:
            continue
        for node in set(path):
            if node < n_accounts:
                per_week[node, w] += 1
    return _trailing(per_week, window_weeks)


def _trailing(per_week: np.ndarray, weeks: int) -> np.ndarray:
    cum = np.cumsum(np.pad(per_week, ((0, 0), (1, 0))), axis=1)
    idx = np.arange(per_week.shape[1]) + 1
    return (cum[:, idx] - cum[:, np.maximum(idx - weeks, 0)]).astype(np.float32)


# ---------------------------------------------------------------------- scatter-gather


def scatter_gather(edges: pd.DataFrame, n_accounts: int, n_weeks: int, max_lag: int = 4,
                   ratio: tuple[float, float] = (0.8, 1.02), window_weeks: int = 4) -> dict[str, np.ndarray]:
    """Two-hop relays ``s -> i -> k`` that pass the money on within ``max_lag`` days.

    For every source/destination pair the number of distinct relaying intermediates is
    counted per week. An account gets the largest such count it takes part in, as the
    source, as the destination and as an intermediate.
    """
    e1 = edges.rename(columns={"src": "s", "dst": "mid", "day": "t1", "amount": "m1"})
    e2 = edges.rename(columns={"src": "mid", "dst": "k", "day": "t2", "amount": "m2"})
    parts = []
    for lag in range(max_lag + 1):
        q = e2.assign(t1=e2["t2"] - lag)
        j = q.merge(e1, on=["mid", "t1"], how="inner")
        j = j[(j["s"] != j["k"]) & (j["m2"] >= ratio[0] * j["m1"]) & (j["m2"] <= ratio[1] * j["m1"])]
        parts.append(j[["s", "mid", "k", "t2"]])
    relays = pd.concat(parts, ignore_index=True)
    relays["week"] = relays["t2"] // 7
    relays = relays.drop_duplicates(["s", "mid", "k", "week"])
    groups = relays.groupby(["s", "k", "week"])["mid"].nunique().rename("n_mid").reset_index()
    relays = relays.merge(groups, on=["s", "k", "week"])

    def best(col: str, frame: pd.DataFrame) -> np.ndarray:
        f = frame[frame[col] < n_accounts]
        g = f.groupby([col, "week"])["n_mid"].max().reset_index()
        per_week = np.zeros((n_accounts, n_weeks), dtype=np.float32)
        g = g[g["week"] < n_weeks]
        per_week[g[col].to_numpy(), g["week"].to_numpy()] = g["n_mid"].to_numpy()
        return _trailing_max(per_week, window_weeks)

    return {
        "sg_as_source": best("s", groups),
        "sg_as_sink": best("k", groups),
        "sg_as_intermediate": best("mid", relays),
    }


def _trailing_max(per_week: np.ndarray, weeks: int) -> np.ndarray:
    out = per_week.copy()
    for k in range(1, weeks):
        out[:, k:] = np.maximum(out[:, k:], per_week[:, :-k])
    return out


# ---------------------------------------------------------------------- neighbourhood


def internal_links(tx: pd.DataFrame, n_accounts: int, n_weeks: int, window_weeks: int = 4) -> pd.DataFrame:
    """Money exchanged between pairs of internal accounts in each trailing window.

    Returns ``account_id, cp, week, amount`` with both directions folded together.
    """
    e = tx[tx["channel"].isin(["transfer", "wire"]) & (tx["src"] < n_accounts) & (tx["dst"] < n_accounts)]
    e = e[e["src"] != e["dst"]]
    both = pd.concat(
        [
            pd.DataFrame({"account_id": e["src"], "cp": e["dst"], "week": e["day"] // 7, "amount": e["amount"]}),
            pd.DataFrame({"account_id": e["dst"], "cp": e["src"], "week": e["day"] // 7, "amount": e["amount"]}),
        ]
    )
    both = both.groupby(["account_id", "cp", "week"], as_index=False)["amount"].sum()
    expanded = pd.concat([both.assign(week=both["week"] + k) for k in range(window_weeks)])
    expanded = expanded[expanded["week"] < n_weeks]
    return expanded.groupby(["account_id", "cp", "week"], as_index=False)["amount"].sum()


def neighbour_stats(links: pd.DataFrame, values: np.ndarray, name: str) -> pd.DataFrame:
    """Flow-weighted mean and maximum of ``values[cp, week]`` over each account's counterparties."""
    v = values[links["cp"].to_numpy(), links["week"].to_numpy()]
    w = links["amount"].to_numpy()
    df = pd.DataFrame({"account_id": links["account_id"], "week": links["week"], "wv": w * v, "w": w, "v": v})
    g = df.groupby(["account_id", "week"]).agg(wv=("wv", "sum"), w=("w", "sum"), vmax=("v", "max"))
    out = pd.DataFrame(index=g.index)
    out[f"nbr_{name}_mean"] = (g["wv"] / g["w"]).astype(np.float32)
    out[f"nbr_{name}_max"] = g["vmax"].astype(np.float32)
    return out.reset_index()


def dense(frame: pd.DataFrame, col: str, n_accounts: int, n_weeks: int, fill: float = 0.0) -> np.ndarray:
    arr = np.full((n_accounts, n_weeks), fill, dtype=np.float32)
    arr[frame["account_id"].to_numpy(), frame["week"].to_numpy()] = frame[col].to_numpy()
    return arr


def cycle_members(cycles) -> dict[int, list[tuple[int, ...]]]:
    """Index cycles by participating node (for case reports)."""
    out = defaultdict(list)
    for path, _, _ in cycles:
        for node in path:
            out[node].append(path)
    return out
