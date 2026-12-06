"""One monitoring study: a bank, its features, and the calendar of train/validation/test weeks."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from flowtrace.config import MonitorConfig
from flowtrace.evaluation import Evaluation, evaluate
from flowtrace.features import FeatureSet, build_features
from flowtrace.rules import run_scenarios
from flowtrace.sim import Bank
from flowtrace.triage import select_alerts


@dataclass
class Study:
    bank: Bank
    fs: FeatureSet
    mcfg: MonitorConfig

    @classmethod
    def prepare(cls, bank: Bank, mcfg: MonitorConfig | None = None) -> Study:
        mcfg = mcfg or MonitorConfig()
        fs = build_features(bank.transactions, bank.accounts, bank.nodes, bank.cfg.n_days, mcfg,
                            bank.cfg.high_risk_jurisdictions)
        return cls(bank, fs, mcfg)

    @property
    def train(self) -> range:
        return range(*self.mcfg.train_weeks)

    @property
    def valid(self) -> range:
        return range(*self.mcfg.valid_weeks)

    @property
    def test(self) -> range:
        return range(*self.mcfg.test_weeks)

    def rule_scores(self) -> pd.DataFrame:
        return run_scenarios(self.fs, self.bank.accounts, self.mcfg.reporting_threshold)

    def alerts(self, scores: pd.DataFrame, weeks: range | None = None, budget: int | None = -1,
               rules: bool = False) -> pd.DataFrame:
        """Weekly alert queue. ``budget=-1`` means the configured capacity, ``None`` no cap."""
        budget = self.mcfg.alerts_per_week if budget == -1 else budget
        return select_alerts(scores, weeks or self.test, budget, self.mcfg.hibernation_weeks,
                             min_score=0.0 if rules else None)

    def evaluate(self, alerts: pd.DataFrame, weeks: range | None = None) -> Evaluation:
        return evaluate(alerts, self.bank.schemes, self.bank.members, weeks or self.test,
                        self.mcfg.detection_grace_days)
