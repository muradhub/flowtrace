import numpy as np

from flowtrace.model import AnomalyBaseline, Detector, DetectorConfig
from flowtrace.report import alert_reasons, write_case_report
from flowtrace.rules import SCENARIOS
from flowtrace.triage import group_cases


def test_rules_run_on_every_row(study):
    r = study.rule_scores()
    assert len(r) == len(study.fs.frame)
    assert {s.code for s in SCENARIOS} <= set(r.columns)
    assert (r.loc[r["n_hits"] == 0, "score"] == 0).all()
    assert (r.loc[r["n_hits"] > 0, "score"] >= 1).all()


def test_detector_beats_chance_and_explains_itself(study, tmp_path):
    det = Detector(DetectorConfig(max_rounds=80, oof_folds=2)).fit(study.fs, study.train, study.valid)
    assert det.stage2 is not None and {"nbr_score_mean", "nbr_score_max"} <= set(det.features2)
    scores = det.score(study.fs)
    test = study.fs.frame["week"].isin(list(study.test)).to_numpy()
    y = study.fs.frame["y"].to_numpy()[test]
    s = scores["score"].to_numpy()[test]
    assert s[y == 1].mean() > 5 * s[y == 0].mean()

    alerts = group_cases(study.alerts(scores), study.fs.links)
    assert alerts.groupby("week").size().max() <= study.mcfg.alerts_per_week
    ev = study.evaluate(alerts)
    assert ev.summary["detection_rate"] > 0.3

    explained = alert_reasons(det, study.fs, alerts)
    assert len(explained) == len(alerts)
    assert all(len(r) >= 1 for r in explained["reasons"])
    case = explained[explained["case_id"] == explained["case_id"].iloc[0]]
    b = study.bank
    path = write_case_report(case, b.transactions, b.accounts, b.nodes, tmp_path, b.cfg.start_date)
    assert path.exists() and "Alerted accounts" in path.read_text(encoding="utf-8")


def test_contributions_add_up_to_the_score(study):
    det = Detector(DetectorConfig(max_rounds=40, propagation=False)).fit(study.fs, study.train, study.valid)
    X = det.design(study.fs).iloc[:200]
    contrib = det.contributions(X)
    raw = det.model.predict(X, num_iteration=det.model.best_iteration or None, raw_score=True)
    bias = raw - contrib.sum(axis=1).to_numpy()
    assert np.allclose(bias, bias[0], atol=1e-6)  # SHAP: contributions + constant = log-odds


def test_anomaly_baseline_scores_every_row(study):
    s = AnomalyBaseline().fit(study.fs, study.train).score(study.fs)
    assert len(s) == len(study.fs.frame) and np.isfinite(s["score"]).all()
