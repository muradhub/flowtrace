"""Daily per-account aggregates and fast trailing windows.

Everything downstream (scenario rules, behavioural features) reads trailing-window sums
from a dense ``accounts x days`` panel. Windows are differences of a cumulative sum, so a
window of any length at any week end costs one subtraction. Monitoring runs weekly: the
features for week ``w`` only use transactions up to the last day of that week.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ACTIVITY_CHANNELS = ("cash", "transfer", "wire")  # what an investigator looks at; cards are spending


@dataclass
class Panel:
    n_accounts: int
    n_days: int
    daily: dict[str, np.ndarray]  # name -> (accounts, days) float32
    _cum: dict[str, np.ndarray]

    @property
    def n_weeks(self) -> int:
        return self.n_days // 7

    def window(self, name: str, days: int, offset_weeks: int = 0) -> np.ndarray:
        """Trailing ``days``-day sum ending at each week end, shape ``(accounts, weeks)``.

        ``offset_weeks`` shifts the window back, e.g. ``window("in_amt", 56, 1)`` is the
        eight weeks before the current one.
        """
        cum = self._cum.get(name)
        if cum is None:
            cum = np.zeros((self.n_accounts, self.n_days + 1), dtype=np.float64)
            np.cumsum(self.daily[name], axis=1, out=cum[:, 1:])
            self._cum[name] = cum
        ends = np.arange(self.n_weeks) * 7 + 7 - 7 * offset_weeks
        starts = np.maximum(ends - days, 0)
        ends = np.clip(ends, 0, self.n_days)
        return (cum[:, ends] - cum[:, starts]).astype(np.float32)


def flows(tx: pd.DataFrame, n_accounts: int) -> pd.DataFrame:
    """One row per (internal account, transaction side): the account's view of its money."""
    src, dst = tx["src"].to_numpy(), tx["dst"].to_numpy()
    out = tx.loc[src < n_accounts, ["txn_id", "day", "src", "dst", "amount", "channel"]]
    out = out.rename(columns={"src": "account_id", "dst": "cp"}).assign(direction="out")
    inn = tx.loc[dst < n_accounts, ["txn_id", "day", "dst", "src", "amount", "channel"]]
    inn = inn.rename(columns={"dst": "account_id", "src": "cp"}).assign(direction="in")
    return pd.concat([out, inn], ignore_index=True)


def build_panel(
    tx: pd.DataFrame,
    accounts: pd.DataFrame,
    nodes: pd.DataFrame,
    n_days: int,
    threshold: float,
    high_risk: tuple[str, ...],
) -> Panel:
    A = len(accounts)
    f = flows(tx, A)
    acct = f["account_id"].to_numpy()
    day = f["day"].to_numpy()
    amt = f["amount"].to_numpy()
    ch = f["channel"].astype(str).to_numpy()
    cp = f["cp"].to_numpy()
    is_in = (f["direction"] == "in").to_numpy()
    kind = nodes.set_index("node_id")["kind"].reindex(np.arange(nodes["node_id"].max() + 1)).to_numpy()
    country = nodes.set_index("node_id")["country"].reindex(np.arange(nodes["node_id"].max() + 1)).to_numpy()
    cp_kind, cp_country = kind[cp], country[cp]
    cp_internal = cp < A
    open_day = accounts["open_day"].to_numpy()
    flat = acct * n_days + day

    def add(mask, values=None):
        w = np.ones(mask.sum()) if values is None else values[mask]
        return np.bincount(flat[mask], weights=w, minlength=A * n_days).reshape(A, n_days).astype(np.float32)

    act = np.isin(ch, ACTIVITY_CHANNELS)
    cash, wire, card = ch == "cash", ch == "wire", ch == "card"
    out = ~is_in & act
    hr = np.isin(cp_country, high_risk) & wire
    whole = (amt >= 2000) & (np.abs(amt / 500 - np.round(amt / 500)) < 1e-6) & (ch != "cash")
    cp_new = np.zeros_like(cp_internal)
    cp_new[cp_internal] = (day[cp_internal] - open_day[cp[cp_internal]]) < 90

    d = {
        "in_amt": add(is_in, amt),
        "in_cnt": add(is_in),
        "out_amt": add(out, amt),
        "out_cnt": add(out),
        "card_amt": add(card, amt),
        "card_cnt": add(card),
        "cash_in_amt": add(is_in & cash, amt),
        "cash_in_cnt": add(is_in & cash),
        "cash_in_near": add(is_in & cash & (amt >= 0.8 * threshold) & (amt < threshold)),
        "cash_in_sub_amt": add(is_in & cash & (amt < threshold), amt),
        "cash_in_sub_cnt": add(is_in & cash & (amt < threshold)),
        "cash_out_amt": add(out & cash, amt),
        "wire_in_amt": add(is_in & wire, amt),
        "wire_out_amt": add(out & wire, amt),
        "hr_amt": add(hr, amt),
        "round_cnt": add(whole & (wire | (ch == "transfer"))),
        "vasp_out_amt": add(out & (cp_kind == "vasp"), amt),
        "big_in_cnt": add(is_in & (amt >= 5000)),
        "big_out_cnt": add(out & (amt >= 5000)),
        "new_acct_in_amt": add(is_in & cp_new.astype(bool), amt),
        "internal_in_amt": add(is_in & cp_internal, amt),
        "activity_cnt": add(act),
    }
    d["matched_out"] = _quick_out(d["in_amt"], d["out_amt"], hold_days=3)
    return Panel(A, n_days, d, {})


def _quick_out(inflow: np.ndarray, outflow: np.ndarray, hold_days: int) -> np.ndarray:
    """Outflow funded by money that arrived in the previous ``hold_days`` days (FIFO).

    A pass-through account spends what it receives almost immediately; an ordinary
    account holds money for a while. Matching outflows against a short-lived buffer of
    recent inflows measures this without transaction-level tracing.
    """
    A, D = inflow.shape
    buf = np.zeros((A, hold_days), dtype=np.float64)  # buf[:, 0] = oldest
    matched = np.zeros((A, D), dtype=np.float32)
    for t in range(D):
        buf[:, -1] += inflow[:, t]
        need = outflow[:, t].astype(np.float64)
        for k in range(hold_days):
            take = np.minimum(buf[:, k], need)
            buf[:, k] -= take
            need -= take
            matched[:, t] += take
        buf[:, :-1] = buf[:, 1:]
        buf[:, -1] = 0.0
    return matched
