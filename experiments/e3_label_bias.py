"""E3: training on the cases the rules found.

A bank's labels are its suspicious activity reports, and those come from the alerts its
rules produced. A model trained on them learns what the rules already see. This
experiment compares three training sets for the same model:

* ``all``: every laundering account-week in the training weeks (only a simulation has this);
* ``rules_found``: only the schemes the capped rule queue detected during the training and
  validation weeks, with all of their member accounts labelled (the investigation is
  assumed to uncover the whole network);
* ``random_same_size``: the same number of schemes, picked at random.

The gap between ``rules_found`` and ``random_same_size`` is the cost of the bias, separate
from the cost of having fewer labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import labels_without, positives_by_typology
from flowtrace.model import Detector, DetectorConfig
from flowtrace.pipeline import Study


def _positives_of(s: Study, scheme_ids) -> pd.DataFrame:
    tx = s.bank.transactions
    bad = tx[tx["is_laundering"] & tx["scheme_id"].isin(list(scheme_ids))]
    rows = []
    for col in ("src", "dst"):
        b = bad[bad[col] < s.bank.n_accounts]
        rows.append(pd.DataFrame({"account_id": b[col], "week": b["day"] // 7}))
    return pd.concat(rows).drop_duplicates()


def run(s: Study, seed: int, scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    history = range(s.train.start, s.valid.stop)
    found = s.evaluate(s.alerts(scores["rules"], weeks=history, rules=True), weeks=history).schemes
    known = set(found.loc[found["detected"], "scheme_id"])
    candidates = found["scheme_id"].to_numpy()
    rng = np.random.default_rng(seed)
    random_known = set(rng.choice(candidates, size=len(known), replace=False)) if len(known) else set()

    all_pos = positives_by_typology(s)[["account_id", "week"]].drop_duplicates()
    rows = []
    for name, ids in (("all", None), ("rules_found", known), ("random_same_size", random_known)):
        if ids is None:
            y = s.fs.frame["y"].to_numpy()
        else:
            keep = _positives_of(s, ids)
            drop = all_pos.merge(keep.assign(_k=1), on=["account_id", "week"], how="left")
            y = labels_without(s, drop[drop["_k"].isna()][["account_id", "week"]])
        det = Detector(DetectorConfig(propagation=False, seed=seed)).fit(s.fs, s.train, s.valid, y=y)
        ev = s.evaluate(s.alerts(det.score(s.fs)))
        tr = s.fs.frame["week"].isin(list(s.train)).to_numpy()
        row = {"seed": seed, "labels": name, "known_schemes": len(ids) if ids is not None else len(candidates),
               "history_schemes": len(candidates), "train_positives": int(y[tr].sum()), **ev.summary}
        rows.append(row)
    return pd.DataFrame(rows)
