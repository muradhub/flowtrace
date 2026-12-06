"""Feature pipeline: from a ledger to one row per (account, week)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from flowtrace.config import MonitorConfig
from flowtrace.features.behaviour import behaviour_features, counterparty_windows
from flowtrace.features.network import (
    cycle_counts,
    dense,
    internal_links,
    money_edges,
    neighbour_stats,
    scatter_gather,
    temporal_cycles,
)
from flowtrace.features.panel import Panel, build_panel, flows

ID_COLS = ("account_id", "week")
LABEL = "y"


@dataclass
class FeatureSet:
    frame: pd.DataFrame
    panel: Panel
    links: pd.DataFrame
    cycles: list
    n_accounts: int
    n_weeks: int

    @property
    def feature_names(self) -> list[str]:
        return [c for c in self.frame.columns if c not in (*ID_COLS, LABEL)]


def weekly_labels(tx: pd.DataFrame, n_accounts: int, n_weeks: int) -> np.ndarray:
    """``y[a, w] = 1`` if account ``a`` moved laundered money during week ``w``."""
    bad = tx[tx["is_laundering"]]
    y = np.zeros((n_accounts, n_weeks), dtype=np.int8)
    for col in ("src", "dst"):
        b = bad[bad[col] < n_accounts]
        w = (b["day"] // 7).to_numpy()
        keep = w < n_weeks
        y[b[col].to_numpy()[keep], w[keep]] = 1
    return y


def build_features(tx: pd.DataFrame, accounts: pd.DataFrame, nodes: pd.DataFrame, n_days: int,
                   mcfg: MonitorConfig | None = None, high_risk: tuple[str, ...] = ()) -> FeatureSet:
    mcfg = mcfg or MonitorConfig()
    A = len(accounts)
    panel = build_panel(tx, accounts, nodes, n_days, mcfg.reporting_threshold, high_risk)
    W = panel.n_weeks
    cp = counterparty_windows(flows(tx, A), A, W)
    frame = behaviour_features(panel, accounts, cp, first_week=mcfg.burn_in_weeks)

    edges = money_edges(tx, nodes)
    cycles = temporal_cycles(edges)
    net = {"cycles_28": cycle_counts(cycles, A, W)}
    net.update(scatter_gather(edges, A, W))
    a, w = frame["account_id"].to_numpy(), frame["week"].to_numpy()
    for name, arr in net.items():
        frame[name] = arr[a, w]

    links = internal_links(tx, A, W)
    quick = dense(frame, "quick_out_28", A, W)
    young = (frame["account_age_days"] < 90).astype(np.float32)
    young_arr = dense(frame.assign(young=young), "young", A, W)
    for name, arr in (("quick_out", quick), ("young", young_arr)):
        stats = neighbour_stats(links, arr, name)
        frame = frame.merge(stats, on=list(ID_COLS), how="left")
    nbr_cols = [c for c in frame.columns if c.startswith("nbr_")]
    frame[nbr_cols] = frame[nbr_cols].fillna(-1.0)

    y = weekly_labels(tx, A, W) if "is_laundering" in tx else np.zeros((A, W), np.int8)
    frame[LABEL] = y[frame["account_id"].to_numpy(), frame["week"].to_numpy()]
    return FeatureSet(frame.reset_index(drop=True), panel, links, cycles, A, W)
