"""E4: which feature families carry the detection? Each family is removed in turn."""

from __future__ import annotations

import pandas as pd

from flowtrace.evaluation import ranking_quality
from flowtrace.model import Detector, DetectorConfig
from flowtrace.pipeline import Study

FAMILIES = {
    "network structure": ("cycles_28", "sg_as_source", "sg_as_sink", "sg_as_intermediate", "nbr_quick_out_mean",
                          "nbr_quick_out_max", "nbr_young_mean", "nbr_young_max"),
    "counterparty novelty": ("new_cp_7", "new_cp_share_7", "new_account_inflow_share_28"),
    "own history": ("in_vs_history", "out_vs_history", "cash_share_change"),
    "peer groups": ("peer_z_in_28", "peer_z_out_28"),
    "KYC profile": ("turnover_vs_declared", "log_declared_turnover", "kyc_risk", "segment", "account_age_days"),
    "flow shape": ("flow_through_7", "flow_through_28", "quick_out_28", "card_share_28"),
    "cash": ("log_cash_in_28", "cash_near_threshold_7", "cash_near_threshold_28", "cash_share_in_28",
             "cash_out_share_28"),
}


def run(s: Study, seed: int) -> pd.DataFrame:
    rows = []
    test_rows = s.fs.frame["week"].isin(list(s.test)).to_numpy()
    y = s.fs.frame["y"].to_numpy()[test_rows]
    for name, cols in (("none", ()), *FAMILIES.items()):
        det = Detector(DetectorConfig(propagation=False, seed=seed, exclude=tuple(cols))).fit(s.fs, s.train, s.valid)
        sc = det.score(s.fs)
        ev = s.evaluate(s.alerts(sc))
        rq = ranking_quality(y, sc["score"].to_numpy()[test_rows])
        rows.append({"seed": seed, "removed": name, **ev.summary, **rq})
    return pd.DataFrame(rows)
