"""Operational metrics for a transaction-monitoring system.

Banks do not run detectors at a threshold; they run them at a capacity. The questions are
therefore "with the alerts my team can work each week, how many laundering schemes do we
catch, how much of the money, and how soon?" and "what share of alerts is worth the
investigator's time?". Account-week ranking metrics (average precision) are reported too,
but they are not what the business feels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return (c - h, c + h)


@dataclass
class Evaluation:
    summary: dict
    schemes: pd.DataFrame  # one row per in-scope scheme with detection outcome
    alerts: pd.DataFrame  # alerts with a ``true_positive`` flag


def match_alerts(alerts: pd.DataFrame, members: pd.DataFrame, grace_days: int) -> pd.DataFrame:
    """All (alert, scheme) pairs where the alerted account was laundering for that scheme."""
    m = alerts.merge(members[["scheme_id", "account_id", "first_day", "last_day"]], on="account_id")
    week_start, week_end = 7 * m["week"], 7 * m["week"] + 6
    return m[(week_end >= m["first_day"]) & (week_start <= m["last_day"] + grace_days)]


def evaluate(
    alerts: pd.DataFrame,
    schemes: pd.DataFrame,
    members: pd.DataFrame,
    weeks: range,
    grace_days: int = 14,
) -> Evaluation:
    first_day, last_day = 7 * weeks.start, 7 * weeks.stop - 1
    in_scope = schemes[(schemes["start_day"] <= last_day) & (schemes["end_day"] >= first_day)].copy()
    mem = members[members["scheme_id"].isin(in_scope["scheme_id"])]
    # only the part of a member's activity that falls inside the evaluation window can be caught
    mem = mem[(mem["last_day"] >= first_day - grace_days) & (mem["first_day"] <= last_day)]
    hits = match_alerts(alerts, mem, grace_days)

    alerts = alerts.copy()
    tp_keys = set(zip(hits["account_id"], hits["week"], strict=True))
    alerts["true_positive"] = [(a, w) in tp_keys for a, w in zip(alerts["account_id"], alerts["week"], strict=True)]

    first_hit = hits.groupby("scheme_id")["week"].min()
    in_scope["detected"] = in_scope["scheme_id"].isin(first_hit.index)
    in_scope["first_alert_day"] = in_scope["scheme_id"].map(first_hit * 7 + 6)
    started_inside = in_scope["start_day"] >= first_day
    in_scope["delay_days"] = np.where(started_inside, in_scope["first_alert_day"] - in_scope["start_day"], np.nan)
    caught = hits.drop_duplicates(["scheme_id", "account_id"]).groupby("scheme_id").size()
    n_active = mem.groupby("scheme_id").size()
    in_scope["accounts_caught"] = in_scope["scheme_id"].map(caught).fillna(0).astype(int)
    in_scope["accounts_active"] = in_scope["scheme_id"].map(n_active).fillna(0).astype(int)

    n, k = len(in_scope), int(in_scope["detected"].sum())
    lo, hi = wilson(k, n)
    n_alerts = len(alerts)
    delays = in_scope.loc[in_scope["detected"] & started_inside, "delay_days"]
    summary = {
        "alerts": n_alerts,
        "alerts_per_week": n_alerts / len(weeks),
        "alert_precision": float(alerts["true_positive"].mean()) if n_alerts else float("nan"),
        "schemes": n,
        "schemes_detected": k,
        "detection_rate": k / n if n else float("nan"),
        "detection_ci_low": lo,
        "detection_ci_high": hi,
        "value_detected": float(in_scope.loc[in_scope["detected"], "amount"].sum() / in_scope["amount"].sum())
        if n else float("nan"),
        "account_recall": float(in_scope["accounts_caught"].sum() / max(in_scope["accounts_active"].sum(), 1)),
        "median_delay_days": float(delays.median()) if len(delays) else float("nan"),
    }
    for typ, g in in_scope.groupby("typology"):
        summary[f"detect_{typ}"] = float(g["detected"].mean())
    return Evaluation(summary, in_scope.reset_index(drop=True), alerts)


def ranking_quality(y: np.ndarray, score: np.ndarray) -> dict:
    """Account-week average precision and the lift in the top 1 % of rows."""
    if y.sum() == 0:
        return {"average_precision": float("nan"), "lift_top1pct": float("nan")}
    k = max(int(0.01 * len(y)), 1)
    top = np.argsort(-score, kind="stable")[:k]
    return {
        "average_precision": float(average_precision_score(y, score)),
        "lift_top1pct": float(y[top].mean() / y.mean()),
    }


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired comparison of two detectors over the same simulated banks (one value per seed)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    out = {"mean_diff": float(d.mean())}
    if len(d) > 1 and np.any(d != 0):
        out["wilcoxon_p"] = float(stats.wilcoxon(a, b).pvalue)
    return out
