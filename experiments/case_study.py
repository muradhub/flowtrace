"""Model-card statistics and an example case file, from the first held-out bank.

    python -m experiments.case_study

Writes ``docs/example_case/`` (the largest case of the test period, as an investigator
would receive it), ``docs/figures/feature_importance.png`` and ``results/model_card.json``:
global importance, score and feature stability between training and test weeks
(population stability index), and calibration on the test weeks.
"""

from __future__ import annotations

import json
import shutil
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import RESULTS, ROOT, SEEDS, setup_logging, study
from experiments.figures import FIG, MUTED, TEXT, _save
from flowtrace.model import Detector, DetectorConfig
from flowtrace.model.explain import REASONS
from flowtrace.report import alert_reasons, write_case_report
from flowtrace.triage import group_cases


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index over the expected sample's deciles."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    e = np.histogram(np.clip(expected, edges[0], edges[-1]), edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def main() -> None:
    setup_logging("case_study")
    warnings.filterwarnings("ignore", category=UserWarning)
    seed = SEEDS[0]
    s = study(seed)
    det = Detector(DetectorConfig(seed=seed)).fit(s.fs, s.train, s.valid)
    scores = det.score(s.fs)
    f = s.fs.frame
    tr = f["week"].isin(list(s.train)).to_numpy()
    te = f["week"].isin(list(s.test)).to_numpy()

    # global importance: mean |SHAP| over the test weeks
    X = det.design(s.fs)
    sample = np.flatnonzero(te)
    sample = np.random.default_rng(0).choice(sample, min(20_000, len(sample)), replace=False)
    contrib = det.contributions(X.iloc[sample])
    imp = contrib.abs().mean().sort_values(ascending=False)
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(range(len(top)), top.values, 0.6, color="#257de0", edgecolor="white")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([REASONS.get(n, (n,))[0] + f"  ({n})" for n in top.index], fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean |SHAP| (log-odds), test weeks", color=TEXT)
    ax.set_title("What the final model relies on", loc="left", fontsize=10, color=TEXT)
    ax.tick_params(colors=MUTED)
    _save(fig, "feature_importance.png")

    # stability and calibration
    p = scores["score"].to_numpy()
    y = f["y"].to_numpy()
    feats = {n: psi(X.loc[tr, n].to_numpy(float), X.loc[te, n].to_numpy(float))
             for n in imp.head(15).index if n != "segment"}
    bins = np.array([0, 0.01, 0.05, 0.2, 0.5, 0.8, 1.0])
    idx = np.digitize(p[te], bins[1:-1])
    calib = [{"bin": f"{bins[i]:.2f}-{bins[i + 1]:.2f}", "rows": int((idx == i).sum()),
              "mean_score": float(p[te][idx == i].mean()) if (idx == i).any() else None,
              "observed_rate": float(y[te][idx == i].mean()) if (idx == i).any() else None}
             for i in range(len(bins) - 1)]
    card = {
        "seed": seed,
        "train_rows": int(tr.sum()), "test_rows": int(te.sum()),
        "train_positive_rate": float(y[tr].mean()), "test_positive_rate": float(y[te].mean()),
        "stage1_rounds": int(det.stage1.best_iteration), "stage2_rounds": int(det.stage2.best_iteration),
        "importance_top15": {k: round(float(v), 4) for k, v in imp.head(15).items()},
        "psi_score": psi(p[tr], p[te]),
        "psi_features": {k: round(v, 4) for k, v in feats.items()},
        "calibration_test": calib,
    }
    (RESULTS / "model_card.json").write_text(json.dumps(card, indent=2))

    # the largest case of the test period
    alerts = alert_reasons(det, s.fs, group_cases(s.alerts(scores), s.fs.links))
    sizes = alerts.groupby("case_id").agg(n=("account_id", "size"), score=("score", "max"))
    case_id = sizes.sort_values(["n", "score"], ascending=False).index[0]
    out = ROOT / "docs" / "example_case"
    shutil.rmtree(out, ignore_errors=True)
    b = s.bank
    path = write_case_report(alerts[alerts["case_id"] == case_id], b.transactions, b.accounts, b.nodes, out,
                             b.cfg.start_date)
    shutil.copy(out / f"case_{case_id}.png", FIG / "example_case.png")
    truth = b.members[b.members["account_id"].isin(alerts.loc[alerts["case_id"] == case_id, "account_id"])]
    print(f"example case {case_id}: {path}")
    print("ground truth for its accounts:\n", truth.merge(b.schemes[["scheme_id", "amount"]]).to_string())
    alerts.drop(columns="reasons").to_csv(RESULTS / f"alerts_seed{seed}.csv", index=False)


if __name__ == "__main__":
    main()
