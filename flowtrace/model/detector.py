"""Supervised detector with network risk propagation, and an unsupervised baseline.

Stage 1 is a gradient-boosted classifier on behavioural and network-structure features.
Stage 2 adds, for every account, the stage-1 risk of the accounts it exchanged money with:
a mule that looks unremarkable alone is ranked up when its counterparties look like mules
too. Stage-1 scores used to build the stage-2 training features are out-of-fold (grouped
by account), so the second stage never learns from scores that saw their own label.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupKFold

from flowtrace.features import FeatureSet
from flowtrace.features.network import dense, neighbour_stats

NBR_SCORE = ("nbr_score_mean", "nbr_score_max")


@dataclass
class DetectorConfig:
    num_leaves: int = 31
    learning_rate: float = 0.08
    max_rounds: int = 600
    early_stopping: int = 60
    min_child_samples: int = 40
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    lambda_l2: float = 1.0
    propagation: bool = True
    oof_folds: int = 4
    seed: int = 0
    exclude: tuple[str, ...] = ()  # feature names to leave out (ablations)


@dataclass
class Detector:
    cfg: DetectorConfig = field(default_factory=DetectorConfig)
    stage1: lgb.Booster | None = None
    stage2: lgb.Booster | None = None
    features1: list[str] = field(default_factory=list)
    features2: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ training
    def _params(self) -> dict:
        c = self.cfg
        return {
            "objective": "binary",
            "metric": "average_precision",
            "num_leaves": c.num_leaves,
            "learning_rate": c.learning_rate,
            "min_child_samples": c.min_child_samples,
            "feature_fraction": c.feature_fraction,
            "bagging_fraction": c.bagging_fraction,
            "bagging_freq": 1,
            "lambda_l2": c.lambda_l2,
            "seed": c.seed,
            "deterministic": True,
            "num_threads": 8,
            "verbosity": -1,
        }

    def _train(self, X, y, Xv, yv, rounds: int | None = None) -> lgb.Booster:
        dtrain = lgb.Dataset(X, y, free_raw_data=False)
        if rounds is not None:
            return lgb.train(self._params(), dtrain, num_boost_round=rounds)
        dvalid = lgb.Dataset(Xv, yv, reference=dtrain)
        return lgb.train(
            self._params(), dtrain, num_boost_round=self.cfg.max_rounds, valid_sets=[dvalid],
            callbacks=[lgb.early_stopping(self.cfg.early_stopping, verbose=False)],
        )

    def fit(self, fs: FeatureSet, train_weeks: range, valid_weeks: range, y: np.ndarray | None = None) -> Detector:
        """Train on ``train_weeks``; early-stop on ``valid_weeks``.

        ``y`` overrides the frame's labels, e.g. to train only on the cases a bank knows about.
        """
        f = fs.frame
        y = f["y"].to_numpy() if y is None else np.asarray(y)
        tr = f["week"].isin(list(train_weeks)).to_numpy()
        va = f["week"].isin(list(valid_weeks)).to_numpy()
        self.features1 = [c for c in fs.feature_names if c not in self.cfg.exclude]
        X = f[self.features1]
        self.stage1 = self._train(X[tr], y[tr], X[va], y[va])
        if not self.cfg.propagation:
            return self

        rounds = max(self.stage1.best_iteration, 50)
        s1 = self.stage1.predict(X, num_iteration=self.stage1.best_iteration)
        oof = np.zeros(tr.sum())
        groups = f.loc[tr, "account_id"].to_numpy()
        Xtr, ytr = X[tr].reset_index(drop=True), y[tr]
        for fit_idx, oof_idx in GroupKFold(self.cfg.oof_folds).split(Xtr, ytr, groups):
            m = self._train(Xtr.iloc[fit_idx], ytr[fit_idx], None, None, rounds=rounds)
            oof[oof_idx] = m.predict(Xtr.iloc[oof_idx])
        s1[tr] = oof
        X2 = self._with_neighbours(fs, s1)
        self.features2 = list(X2.columns)
        self.stage2 = self._train(X2[tr], y[tr], X2[va], y[va])
        return self

    def _with_neighbours(self, fs: FeatureSet, s1: np.ndarray) -> pd.DataFrame:
        f = fs.frame
        arr = dense(f.assign(s1=s1), "s1", fs.n_accounts, fs.n_weeks)
        nb = neighbour_stats(fs.links, arr, "score")
        X2 = f[["account_id", "week", *self.features1]].merge(nb, on=["account_id", "week"], how="left")
        X2[list(NBR_SCORE)] = X2[list(NBR_SCORE)].fillna(-1.0)
        return X2.drop(columns=["account_id", "week"])

    # ------------------------------------------------------------------ scoring
    def design(self, fs: FeatureSet) -> pd.DataFrame:
        """The final model's input matrix for every row of the frame."""
        X = fs.frame[self.features1]
        if self.stage2 is None:
            return X
        s1 = self.stage1.predict(X, num_iteration=self.stage1.best_iteration)
        return self._with_neighbours(fs, s1)

    @property
    def model(self) -> lgb.Booster:
        return self.stage2 if self.stage2 is not None else self.stage1

    def score(self, fs: FeatureSet) -> pd.DataFrame:
        X = self.design(fs)
        p = self.model.predict(X, num_iteration=self.model.best_iteration or None)
        return fs.frame[["account_id", "week"]].assign(score=p)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-feature SHAP contributions (log-odds) of the final model."""
        c = self.model.predict(X, num_iteration=self.model.best_iteration or None, pred_contrib=True)
        return pd.DataFrame(c[:, :-1], columns=X.columns, index=X.index)


class AnomalyBaseline:
    """Isolation forest on the same features: what you get without any labels."""

    def __init__(self, seed: int = 0, exclude: tuple[str, ...] = ()):
        self.seed = seed
        self.exclude = exclude
        self.model: IsolationForest | None = None
        self.features: list[str] = []

    def _X(self, fs: FeatureSet) -> np.ndarray:
        X = fs.frame[self.features].copy()
        X["segment"] = X["segment"].cat.codes
        return X.to_numpy(dtype=np.float32)

    def fit(self, fs: FeatureSet, train_weeks: range) -> AnomalyBaseline:
        self.features = [c for c in fs.feature_names if c not in self.exclude]
        tr = fs.frame["week"].isin(list(train_weeks)).to_numpy()
        self.model = IsolationForest(n_estimators=300, max_samples=4096, random_state=self.seed, n_jobs=-1)
        self.model.fit(self._X(fs)[tr])
        return self

    def score(self, fs: FeatureSet) -> pd.DataFrame:
        return fs.frame[["account_id", "week"]].assign(score=-self.model.score_samples(self._X(fs)))
