"""Turn scores into the weekly alert queue an investigation team can actually work."""

from __future__ import annotations

import numpy as np
import pandas as pd


def select_alerts(
    scores: pd.DataFrame,
    weeks: range,
    budget: int | None,
    hibernation_weeks: int = 4,
    min_score: float | None = None,
) -> pd.DataFrame:
    """Pick at most ``budget`` accounts per week, highest score first.

    ``scores`` has columns ``account_id, week, score``. An account alerted in week ``w``
    is not alerted again before week ``w + hibernation_weeks``: its case is already with
    an investigator. Rows with ``score <= min_score`` are never alerted (a rule engine
    only alerts on scenario hits). ``budget=None`` alerts every eligible row.
    """
    s = scores[scores["week"].isin(list(weeks))]
    if min_score is not None:
        s = s[s["score"] > min_score]
    s = s.sort_values(["week", "score"], ascending=[True, False], kind="stable")
    last_alert: dict[int, int] = {}
    picked = []
    for week, grp in s.groupby("week", sort=True):
        n = 0
        for acc, score in zip(grp["account_id"].to_numpy(), grp["score"].to_numpy(), strict=True):
            if budget is not None and n >= budget:
                break
            prev = last_alert.get(int(acc))
            if prev is not None and week - prev < hibernation_weeks:
                continue
            last_alert[int(acc)] = int(week)
            picked.append((int(acc), int(week), float(score), n))
            n += 1
    return pd.DataFrame(picked, columns=["account_id", "week", "score", "rank"])


def group_cases(alerts: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Merge alerts of the same week into cases when the accounts exchanged money recently.

    Investigators work networks, not single accounts: eight alerted mules that all paid
    the same collector are one investigation. ``links`` is the trailing-window table of
    money exchanged between internal accounts (``account_id, cp, week, amount``).
    """
    alerts_by_week = alerts.groupby("week")
    if not alerts_by_week.ngroups:
        return alerts.assign(case_id=pd.Series(dtype=str))

    link_rows_by_week = links.groupby("week", sort=False).indices
    out = []
    for week, grp in alerts_by_week:
        accs = grp["account_id"].to_numpy()
        parent = {int(a): int(a) for a in accs}

        def find(x, parent=parent):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        rows = link_rows_by_week.get(week)
        if rows is not None:
            weekly_links = links.iloc[rows]
            linked_alerts = weekly_links[weekly_links["account_id"].isin(accs) & weekly_links["cp"].isin(accs)]
            for a, b in linked_alerts[["account_id", "cp"]].itertuples(index=False, name=None):
                ra, rb = find(int(a)), find(int(b))
                if ra != rb:
                    parent[ra] = rb
        roots = np.array([find(int(a)) for a in accs])
        g = grp.assign(case_root=roots)
        g["case_id"] = g["week"].astype(str) + "-" + g["case_root"].astype(str)
        out.append(g.drop(columns="case_root"))
    return pd.concat(out, ignore_index=True)
