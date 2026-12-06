"""Reason codes: why an account was alerted, in an investigator's words.

An alert that says "score 0.93" gets a raised eyebrow from an investigator and a finding
from the regulator. Each alert therefore carries its strongest contributing factors,
taken from the model's exact Shapley contributions (TreeSHAP), rendered as sentences that
quote the account's own numbers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# feature -> (short label, sentence template using {v} for the value)
REASONS: dict[str, tuple[str, str]] = {
    "log_in_7": ("High inflow", "inflow of {v:,.0f} this week"),
    "log_out_7": ("High outflow", "outflow of {v:,.0f} this week"),
    "log_in_28": ("High inflow", "inflow of {v:,.0f} in 28 days"),
    "log_out_28": ("High outflow", "outflow of {v:,.0f} in 28 days"),
    "internal_inflow_share_28": ("Inflow from other customers", "{v:.0%} of inflow came from other customers"),
    "log_declared_turnover": ("Declared turnover", "declared monthly turnover of {v:,.0f}"),
    "kyc_risk": ("KYC risk rating", "KYC risk rating {v:.0f} (0 low, 2 high)"),
    "big_in_cnt_28": ("Large credits", "{v:.0f} credits of 5,000 or more in 28 days"),
    "big_out_cnt_28": ("Large debits", "{v:.0f} debits of 5,000 or more in 28 days"),
    "in_cnt_7": ("Many credits", "{v:.0f} credits this week"),
    "out_cnt_7": ("Many debits", "{v:.0f} debits this week"),
    "in_vs_history": ("Inflow spike", "inflow this week is {v:.0f}x its usual weekly level"),
    "out_vs_history": ("Outflow spike", "outflow this week is {v:.0f}x its usual weekly level"),
    "turnover_vs_declared": (
        "Above declared profile", "turnover over 28 days is {v:.1f}x the amount declared at onboarding"
    ),
    "flow_through_7": ("Pass-through", "{v:.0%} of this week's money in went straight back out"),
    "flow_through_28": ("Pass-through", "in- and outflow over 28 days match to {v:.0%}"),
    "quick_out_28": ("Rapid onward transfer", "{v:.0%} of inflow left within 3 days of arriving"),
    "card_share_28": ("No everyday spending", "card spending is only {v:.0%} of outgoing money"),
    "cash_near_threshold_7": ("Structuring", "{v:.0f} cash deposit(s) just below the reporting threshold this week"),
    "cash_near_threshold_28": ("Structuring", "{v:.0f} cash deposit(s) just below the reporting threshold in 28 days"),
    "log_cash_in_28": ("Cash intensive", "cash deposits of {v:,.0f} in 28 days"),
    "cash_share_in_28": ("Cash share", "{v:.0%} of inflow is cash"),
    "cash_share_change": ("Cash share rising", "cash share of inflow up {v:+.0%} against the previous two months"),
    "cash_out_share_28": ("Cash withdrawals", "{v:.0%} of outflow withdrawn in cash"),
    "log_high_risk_28": ("High-risk jurisdictions", "wires of {v:,.0f} with high-risk jurisdictions in 28 days"),
    "high_risk_share_28": ("High-risk jurisdictions", "{v:.0%} of wire volume involves high-risk jurisdictions"),
    "log_wire_28": ("Wire activity", "wire transfers of {v:,.0f} in 28 days"),
    "round_amounts_28": ("Round amounts", "{v:.0f} round-amount transfers in 28 days"),
    "vasp_share_out_28": ("Crypto off-ramp", "{v:.0%} of outflow sent to crypto-asset exchanges"),
    "new_account_inflow_share_28": (
        "Funds from new accounts", "{v:.0%} of inflow came from accounts opened in the last 90 days"
    ),
    "n_in_cp_7": ("Many senders", "{v:.0f} different senders this week"),
    "n_out_cp_7": ("Many recipients", "{v:.0f} different recipients this week"),
    "n_in_cp_28": ("Many senders", "{v:.0f} different senders in 28 days"),
    "n_out_cp_28": ("Many recipients", "{v:.0f} different recipients in 28 days"),
    "new_cp_7": ("New counterparties", "{v:.0f} counterparties never seen before this week"),
    "new_cp_share_7": ("New counterparties", "{v:.0%} of this week's counterparties are new"),
    "account_age_days": ("New account", "account opened {v:.0f} days ago"),
    "peer_z_in_28": ("Unusual for peers", "inflow is {v:.1f} robust SDs above similar customers"),
    "peer_z_out_28": ("Unusual for peers", "outflow is {v:.1f} robust SDs above similar customers"),
    "cycles_28": ("Round-tripping", "part of {v:.0f} money cycle(s) that returned to their origin"),
    "sg_as_source": ("Scatter-gather", "split money over {v:.0f} intermediaries that sent it on to one destination"),
    "sg_as_sink": ("Scatter-gather", "received money relayed through {v:.0f} intermediaries from one source"),
    "sg_as_intermediate": ("Relay", "relayed money in a scatter-gather pattern with {v:.0f} other intermediaries"),
    "nbr_quick_out_mean": ("Pass-through counterparties", "counterparties forward {v:.0%} of their inflow within days"),
    "nbr_young_mean": ("New-account counterparties", "{v:.0%} of money exchanged is with accounts opened recently"),
    "nbr_score_max": ("Linked to risky accounts", "exchanged money with an account scored {v:.2f}"),
    "nbr_score_mean": ("Linked to risky accounts", "counterparties' flow-weighted risk score is {v:.2f}"),
}

LOG_FEATURES = {
    "log_cash_in_28", "log_high_risk_28", "log_wire_28", "log_in_7", "log_out_7", "log_in_28", "log_out_28",
    "log_declared_turnover",
}


def _value(name: str, v: float) -> float:
    return 10**v - 1 if name in LOG_FEATURES else v


def reason_codes(contrib: pd.DataFrame, X: pd.DataFrame, top: int = 3) -> list[list[dict]]:
    """The ``top`` features pushing each row's score up, as labelled sentences."""
    out = []
    names = np.array(contrib.columns)
    for i in range(len(contrib)):
        c = contrib.iloc[i].to_numpy()
        order = np.argsort(-c)
        reasons, seen = [], set()
        for j in order:
            if c[j] <= 0 or len(reasons) == top:
                break
            name = names[j]
            label, template = REASONS.get(name, (name.replace("_", " "), f"{name} = {{v:.3g}}"))
            if label in seen:
                continue
            seen.add(label)
            value = X.iloc[i][name]
            text = template.format(v=_value(name, float(value))) if np.isreal(value) else f"{name} = {value}"
            reasons.append({"feature": name, "label": label, "text": text, "contribution": float(c[j])})
        out.append(reasons)
    return out
