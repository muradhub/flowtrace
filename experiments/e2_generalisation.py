"""E2: leave-one-typology-out. Does the model catch a scheme it was never shown?

Criminals change methods; a supervised model only knows the cases it was trained on. For
each typology the model is retrained with that typology's training positives relabelled
as negatives (which is what an unknown scheme is in a bank's data) and is then scored on
the test weeks for that typology alone, next to the rules, the unsupervised baseline and
the same model trained with all labels.
"""

from __future__ import annotations

import pandas as pd

from experiments.common import labels_without, positives_by_typology
from flowtrace.config import TYPOLOGIES
from flowtrace.model import Detector, DetectorConfig
from flowtrace.pipeline import Study


def run(s: Study, seed: int, scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    pos = positives_by_typology(s)
    keys = ["account_id", "week"]
    rows = []
    base = {name: s.evaluate(s.alerts(scores[name], rules=name == "rules")).schemes
            for name in ("rules", "isolation_forest", "gbm")}
    for typ in TYPOLOGIES:
        mine = pos[pos["typology"] == typ][keys].drop_duplicates()
        others = pos[pos["typology"] != typ][keys].drop_duplicates()
        only_mine = mine.merge(others.assign(_o=1), on=keys, how="left")
        only_mine = only_mine[only_mine["_o"].isna()][keys]
        y = labels_without(s, only_mine)
        det = Detector(DetectorConfig(propagation=False, seed=seed)).fit(s.fs, s.train, s.valid, y=y)
        held_out = s.evaluate(s.alerts(det.score(s.fs))).schemes
        for name, sch in (*base.items(), ("gbm_unseen", held_out)):
            t = sch[sch["typology"] == typ]
            rows.append({"seed": seed, "typology": typ, "detector": name, "schemes": len(t),
                         "detected": int(t["detected"].sum())})
    return pd.DataFrame(rows)
