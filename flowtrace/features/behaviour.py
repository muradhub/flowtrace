"""Behavioural features for each (account, week).

Each feature answers a question an investigator would ask: is this much more money than
usual, more than the customer declared, more than similar customers move? Does money stay
or pass straight through? Is it cash, and just under the reporting threshold? Who are the
counterparties, and are they new?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from flowtrace.features.panel import Panel

SEGMENTS = (
    "retail", "freelancer", "student", "remitter", "landlord", "sme_cash", "sme_trade", "sme_service", "corporate",
)
KYC = ("low", "medium", "high")


def counterparty_windows(f: pd.DataFrame, n_accounts: int, n_weeks: int) -> dict[str, np.ndarray]:
    """Distinct and first-seen counterparties per account-week (transfers and wires only)."""
    g = f[f["channel"].isin(["transfer", "wire"])][["account_id", "cp", "day", "direction"]].copy()
    g["week"] = g["day"] // 7
    pairs = g.drop_duplicates(["account_id", "cp", "direction", "week"])
    out = {}
    for direction in ("in", "out"):
        p = pairs[pairs["direction"] == direction]
        for weeks in (1, 4):
            expanded = pd.concat([p.assign(week=p["week"] + k) for k in range(weeks)])
            expanded = expanded[expanded["week"] < n_weeks].drop_duplicates(["account_id", "cp", "week"])
            out[f"n_{direction}_cp_{7 * weeks}"] = _dense(expanded, n_accounts, n_weeks)
    first = pairs.groupby(["account_id", "cp"])["week"].min().reset_index()
    out["new_cp_7"] = _dense(first, n_accounts, n_weeks)
    return out


def _dense(df: pd.DataFrame, n_accounts: int, n_weeks: int, value: str | None = None) -> np.ndarray:
    flat = df["account_id"].to_numpy() * n_weeks + df["week"].to_numpy()
    w = None if value is None else df[value].to_numpy()
    return np.bincount(flat, weights=w, minlength=n_accounts * n_weeks).reshape(n_accounts, n_weeks)


def _log(x):
    return np.log10(1.0 + np.maximum(x, 0.0))


def _ratio(a, b, eps=1.0):
    return a / (b + eps)


def behaviour_features(panel: Panel, accounts: pd.DataFrame, cp: dict[str, np.ndarray],
                       first_week: int) -> pd.DataFrame:
    """Feature table for every account-week with any cash, transfer or wire activity."""
    P = panel
    W = P.n_weeks
    win = P.window
    in7, in28, out7, out28 = win("in_amt", 7), win("in_amt", 28), win("out_amt", 7), win("out_amt", 28)
    card28 = win("card_amt", 28)
    hist_in = win("in_amt", 56, offset_weeks=1) / 8.0
    hist_out = win("out_amt", 56, offset_weeks=1) / 8.0
    cash_in28 = win("cash_in_amt", 28)
    cash_share_now = _ratio(cash_in28, in28)
    cash_share_before = _ratio(win("cash_in_amt", 56, offset_weeks=4), win("in_amt", 56, offset_weeks=4))
    wire28 = win("wire_in_amt", 28) + win("wire_out_amt", 28)
    hr28 = win("hr_amt", 28)
    declared = accounts["declared_turnover"].to_numpy()[:, None]

    feats = {
        "log_in_7": _log(in7),
        "log_out_7": _log(out7),
        "log_in_28": _log(in28),
        "log_out_28": _log(out28),
        "in_cnt_7": win("in_cnt", 7),
        "out_cnt_7": win("out_cnt", 7),
        "in_vs_history": _ratio(in7, hist_in, 100.0),
        "out_vs_history": _ratio(out7, hist_out, 100.0),
        "turnover_vs_declared": _ratio(np.maximum(in28, out28), declared, 100.0),
        "flow_through_7": _ratio(np.minimum(in7, out7), np.maximum(in7, out7)),
        "flow_through_28": _ratio(np.minimum(in28, out28), np.maximum(in28, out28)),
        "quick_out_28": _ratio(win("matched_out", 28), in28, 100.0),
        "card_share_28": _ratio(card28, out28 + card28, 10.0),
        "log_cash_in_28": _log(cash_in28),
        "cash_near_threshold_7": win("cash_in_near", 7),
        "cash_near_threshold_28": win("cash_in_near", 28),
        "cash_share_in_28": cash_share_now,
        "cash_share_change": cash_share_now - cash_share_before,
        "cash_out_share_28": _ratio(win("cash_out_amt", 28), out28),
        "log_wire_28": _log(wire28),
        "high_risk_share_28": _ratio(hr28, wire28),
        "log_high_risk_28": _log(hr28),
        "round_amounts_28": win("round_cnt", 28),
        "vasp_share_out_28": _ratio(win("vasp_out_amt", 28), out28),
        "big_in_cnt_28": win("big_in_cnt", 28),
        "big_out_cnt_28": win("big_out_cnt", 28),
        "new_account_inflow_share_28": _ratio(win("new_acct_in_amt", 28), in28),
        "internal_inflow_share_28": _ratio(win("internal_in_amt", 28), in28),
        "n_in_cp_7": cp["n_in_cp_7"],
        "n_out_cp_7": cp["n_out_cp_7"],
        "n_in_cp_28": cp["n_in_cp_28"],
        "n_out_cp_28": cp["n_out_cp_28"],
        "new_cp_7": cp["new_cp_7"],
        "new_cp_share_7": _ratio(cp["new_cp_7"], cp["n_in_cp_7"] + cp["n_out_cp_7"]),
    }
    activity = win("activity_cnt", 7)

    weeks = np.arange(W)
    week_end = weeks * 7 + 6
    open_day = accounts["open_day"].to_numpy()
    age = week_end[None, :] - open_day[:, None]
    mask = (activity > 0) & (age >= 0) & (weeks[None, :] >= first_week)
    a_idx, w_idx = np.nonzero(mask)

    df = pd.DataFrame({"account_id": a_idx, "week": w_idx})
    for name, arr in feats.items():
        df[name] = np.asarray(arr)[a_idx, w_idx].astype(np.float32)
    df["account_age_days"] = age[a_idx, w_idx].astype(np.float32)
    seg = accounts["segment"].to_numpy()[a_idx]
    df["segment"] = pd.Categorical(seg, categories=SEGMENTS)
    df["is_business"] = (accounts["kind"].to_numpy()[a_idx] == "business").astype(np.int8)
    df["is_savings"] = (accounts["kind"].to_numpy()[a_idx] == "savings").astype(np.int8)
    df["kyc_risk"] = pd.Categorical(accounts["kyc_risk"].to_numpy()[a_idx], categories=KYC).codes.astype(np.int8)
    df["log_declared_turnover"] = _log(accounts["declared_turnover"].to_numpy()[a_idx]).astype(np.float32)
    df["peer_z_in_28"] = _peer_z(df, "log_in_28")
    df["peer_z_out_28"] = _peer_z(df, "log_out_28")
    return df


def _peer_z(df: pd.DataFrame, col: str) -> np.ndarray:
    """Robust z-score of ``col`` within the same segment and week (peer-group analysis)."""
    g = df.groupby(["segment", "week"], observed=True)[col]
    med = g.transform("median")
    mad = g.transform(lambda s: (s - s.median()).abs().median())
    return ((df[col] - med) / (1.4826 * mad + 0.05)).astype(np.float32).to_numpy()
