"""E1: rules vs anomaly detection vs supervised models, at the team's capacity and beyond.

For each simulated bank: the production rule set (uncapped, and capped at capacity), an
isolation forest on the same features, the stage-1 gradient-boosted model and the full
model with network propagation. Every detector fills the same weekly queue with the same
hibernation policy, and is scored on the same held-out weeks.
"""

from __future__ import annotations

import time

import pandas as pd

from experiments.common import BUDGETS, log
from flowtrace.evaluation import ranking_quality
from flowtrace.model import AnomalyBaseline, Detector, DetectorConfig
from flowtrace.pipeline import Study


def detector_scores(s: Study, seed: int) -> dict[str, pd.DataFrame]:
    t = time.time()
    out = {"rules": s.rule_scores()}
    out["isolation_forest"] = AnomalyBaseline(seed=seed).fit(s.fs, s.train).score(s.fs)
    out["gbm"] = Detector(DetectorConfig(propagation=False, seed=seed)).fit(s.fs, s.train, s.valid).score(s.fs)
    det = Detector(DetectorConfig(seed=seed)).fit(s.fs, s.train, s.valid)
    out["gbm_network"] = det.score(s.fs)
    log.info("seed %d: trained detectors in %.0fs", seed, time.time() - t)
    return out


def run(s: Study, seed: int, scores: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, schemes = [], []
    test_rows = s.fs.frame["week"].isin(list(s.test)).to_numpy()
    y = s.fs.frame["y"].to_numpy()[test_rows]
    for name, sc in scores.items():
        is_rules = name == "rules"
        rq = ranking_quality(y, sc["score"].to_numpy()[test_rows])
        budgets = (*BUDGETS, None) if is_rules else BUDGETS
        for budget in budgets:
            ev = s.evaluate(s.alerts(sc, budget=budget, rules=is_rules))
            rows.append({"seed": seed, "detector": name, "budget": budget if budget else -1, **ev.summary, **rq})
            if budget == s.mcfg.alerts_per_week:
                schemes.append(ev.schemes.assign(seed=seed, detector=name))
    return pd.DataFrame(rows), pd.concat(schemes, ignore_index=True)
