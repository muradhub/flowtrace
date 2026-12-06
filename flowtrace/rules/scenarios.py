"""Scenario rules of the kind found in commercial transaction-monitoring systems.

Each scenario is a threshold rule over a trailing window, with separate thresholds for
personal and business customers, as most banks segment their rules. Thresholds are
deliberately set at commonly used values rather than tuned on the simulated data, so the
rule engine plays the role of the system a bank already has in production.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from flowtrace.features import FeatureSet


@dataclass(frozen=True)
class Scenario:
    code: str
    title: str
    rule: Callable[[dict[str, np.ndarray]], np.ndarray]


def _v(fs: FeatureSet, accounts: pd.DataFrame, threshold: float) -> dict[str, np.ndarray]:
    """Raw trailing-window quantities for every row of the feature frame."""
    a, w = fs.frame["account_id"].to_numpy(), fs.frame["week"].to_numpy()
    p = fs.panel

    def win(name, days):
        return p.window(name, days)[a, w]

    return {
        "T": threshold,
        "business": accounts["kind"].to_numpy()[a] == "business",
        "in7": win("in_amt", 7),
        "out7": win("out_amt", 7),
        "in28": win("in_amt", 28),
        "out28": win("out_amt", 28),
        "cash_near7": win("cash_in_near", 7),
        "cash_sub_cnt7": win("cash_in_sub_cnt", 7),
        "cash_sub_amt7": win("cash_in_sub_amt", 7),
        "cash_in28": win("cash_in_amt", 28),
        "hr28": win("hr_amt", 28),
        "round28": win("round_cnt", 28),
        "vasp28": win("vasp_out_amt", 28),
        "n_in_cp7": fs.frame["n_in_cp_7"].to_numpy(),
        "n_out_cp7": fs.frame["n_out_cp_7"].to_numpy(),
        "declared": accounts["declared_turnover"].to_numpy()[a],
        "age": fs.frame["account_age_days"].to_numpy(),
    }


def _by_segment(v, personal, business):
    return np.where(v["business"], business, personal)


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "S01", "Structured cash deposits below the reporting threshold",
        lambda v: (v["cash_near7"] >= _by_segment(v, 2, 3))
        | ((v["cash_sub_cnt7"] >= 3) & (v["cash_sub_amt7"] >= _by_segment(v, 1.5, 5.0) * v["T"])),
    ),
    Scenario(
        "S02", "Rapid movement of funds: money in, money out within a week",
        lambda v: (v["in7"] >= _by_segment(v, 10_000, 100_000))
        & (v["out7"] >= 0.8 * v["in7"]) & (v["out7"] <= 1.25 * v["in7"]),
    ),
    Scenario(
        "S03", "Wire transfers with high-risk jurisdictions",
        lambda v: v["hr28"] >= _by_segment(v, 10_000, 50_000),
    ),
    Scenario(
        "S04", "Many incoming counterparties (personal)",
        lambda v: ~v["business"] & (v["n_in_cp7"] >= 6) & (v["in7"] >= 3_000),
    ),
    Scenario(
        "S05", "Many outgoing counterparties (personal)",
        lambda v: ~v["business"] & (v["n_out_cp7"] >= 6) & (v["out7"] >= 3_000),
    ),
    Scenario(
        "S06", "Activity well above the declared profile",
        lambda v: (np.maximum(v["in28"], v["out28"]) >= 3 * v["declared"])
        & (np.maximum(v["in28"], v["out28"]) >= 25_000),
    ),
    Scenario(
        "S07", "Large cash deposits (personal)",
        lambda v: ~v["business"] & (v["cash_in28"] >= 20_000),
    ),
    Scenario(
        "S08", "Repeated round-amount transfers",
        lambda v: v["round28"] >= 3,
    ),
    Scenario(
        "S09", "High value through a newly opened account",
        lambda v: (v["age"] < 90) & (v["in28"] >= 15_000),
    ),
    Scenario(
        "S10", "Large transfers to crypto-asset exchanges (personal)",
        lambda v: ~v["business"] & (v["vasp28"] >= 10_000),
    ),
)


def run_scenarios(fs: FeatureSet, accounts: pd.DataFrame, threshold: float = 10_000.0) -> pd.DataFrame:
    """Evaluate every scenario on every account-week.

    Returns ``account_id, week``, one boolean column per scenario code, ``n_hits`` and a
    ``score`` for queue ordering: the number of scenarios hit, ties broken by the money
    involved, as alert queues are commonly prioritised.
    """
    v = _v(fs, accounts, threshold)
    out = fs.frame[["account_id", "week"]].copy()
    for s in SCENARIOS:
        out[s.code] = s.rule(v)
    codes = [s.code for s in SCENARIOS]
    out["n_hits"] = out[codes].sum(axis=1).astype(np.int16)
    volume = np.log10(1 + np.maximum(v["in28"], v["out28"]))
    out["score"] = np.where(out["n_hits"] > 0, out["n_hits"] + volume / 10.0, 0.0)
    return out
