import numpy as np
import pandas as pd
import pytest

from flowtrace.evaluation import evaluate, wilson
from flowtrace.triage import group_cases, select_alerts


def _scores(rows):
    return pd.DataFrame(rows, columns=["account_id", "week", "score"])


def test_budget_and_order():
    s = _scores([(a, 1, float(a)) for a in range(10)])
    alerts = select_alerts(s, range(1, 2), budget=3)
    assert list(alerts["account_id"]) == [9, 8, 7]
    assert list(alerts["rank"]) == [0, 1, 2]


def test_hibernation_frees_the_slot():
    s = _scores([(1, 1, 0.9), (2, 1, 0.5), (1, 2, 0.95), (2, 2, 0.1), (3, 2, 0.2), (1, 5, 0.9)])
    alerts = select_alerts(s, range(1, 6), budget=1, hibernation_weeks=4)
    assert list(zip(alerts["account_id"], alerts["week"], strict=True)) == [(1, 1), (3, 2), (1, 5)]


def test_rules_only_alert_on_hits():
    s = _scores([(1, 1, 0.0), (2, 1, 1.3)])
    alerts = select_alerts(s, range(1, 2), budget=None, min_score=0.0)
    assert list(alerts["account_id"]) == [2]


def test_group_cases_links_accounts():
    alerts = pd.DataFrame({"account_id": [1, 2, 3, 4], "week": [5, 5, 5, 6], "score": [1, 1, 1, 1]})
    links = pd.DataFrame({"account_id": [1, 4], "cp": [2, 1], "week": [5, 6], "amount": [100.0, 50.0]})
    cases = group_cases(alerts, links)
    ids = cases.set_index("account_id")["case_id"]
    assert ids[1] == ids[2] != ids[3]
    assert cases["case_id"].nunique() == 3


def test_group_cases_preserves_link_order_with_interleaved_weeks():
    alerts = _scores([(1, 5, 1.0), (2, 5, 1.0), (3, 5, 1.0), (1, 6, 1.0), (2, 6, 1.0)])
    links = pd.DataFrame(
        {"account_id": [1, 1, 2], "cp": [2, 3, 3], "week": [5, 6, 5]},
        index=[7, 7, 4],
    )
    cases = group_cases(alerts, links)
    assert cases["case_id"].tolist() == ["5-3", "5-3", "5-3", "6-1", "6-2"]


@pytest.fixture
def truth():
    schemes = pd.DataFrame({"scheme_id": [0, 1, 2], "typology": ["cycle", "fan_out", "cycle"],
                            "amount": [100.0, 300.0, 50.0], "start_day": [70, 72, 10], "end_day": [80, 90, 20]})
    members = pd.DataFrame({"scheme_id": [0, 0, 1, 2], "account_id": [10, 11, 12, 13],
                            "first_day": [70, 71, 72, 10], "last_day": [80, 76, 90, 20]})
    return schemes, members


def test_evaluate(truth):
    schemes, members = truth
    alerts = pd.DataFrame({"account_id": [10, 99, 12, 11], "week": [10, 10, 14, 13], "score": 1.0})
    ev = evaluate(alerts, schemes, members, weeks=range(10, 15), grace_days=14)
    s = ev.summary
    assert s["schemes"] == 2  # scheme 2 ended long before the window
    assert s["schemes_detected"] == 2
    # account 11 stopped on day 76: an alert in days 91-97 is past the 14-day grace period
    assert s["alert_precision"] == pytest.approx(2 / 4)
    assert s["value_detected"] == 1.0
    assert s["account_recall"] == pytest.approx(2 / 3)
    det = ev.schemes.set_index("scheme_id")
    assert det.loc[0, "delay_days"] == 76 - 70
    assert det.loc[1, "delay_days"] == 104 - 72


def test_alert_before_laundering_does_not_count(truth):
    schemes, members = truth
    alerts = pd.DataFrame({"account_id": [12], "week": [9], "score": 1.0})  # days 63-69, before day 72
    ev = evaluate(alerts, schemes, members, weeks=range(9, 15))
    assert ev.summary["schemes_detected"] == 0


def test_wilson_interval():
    lo, hi = wilson(8, 10)
    assert 0.44 < lo < 0.5 and 0.94 < hi < 0.97
    assert all(np.isnan(wilson(0, 0)))
