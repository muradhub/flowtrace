"""Markdown tables of the results, quoted by the README.

    python -m experiments.summarise   # writes results/summary.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import RESULTS
from experiments.figures import DETECTORS, TYPO_LABEL
from flowtrace.evaluation import paired_test, wilson


def _pct(x):
    return f"{x:.0%}"


def _pooled_rate(schemes: pd.DataFrame) -> str:
    k, n = int(schemes["detected"].sum()), len(schemes)
    lo, hi = wilson(k, n)
    return f"{k / n:.0%} ({lo:.0%}-{hi:.0%})"


def benchmark(bench: pd.DataFrame, schemes: pd.DataFrame) -> list[str]:
    cap = 30
    out = ["## E1: detectors at the team's capacity (30 alerts/week)", "",
           "| detector | alerts/week | schemes detected (95% CI) | value detected | laundering accounts alerted "
           "| alert precision | median delay (days) | average precision |",
           "|---|---|---|---|---|---|---|---|"]
    rows = [("rules", -1, "Scenario rules, every hit alerted")] + [(d, cap, DETECTORS[d][0]) for d in DETECTORS]
    for det, budget, name in rows:
        b = bench[(bench["detector"] == det) & (bench["budget"] == budget)]
        if budget == cap:
            sch = schemes[schemes["detector"] == det]
            rate = _pooled_rate(sch)
            value = sch.loc[sch["detected"], "amount"].sum() / sch["amount"].sum()
        else:
            k, n = b["schemes_detected"].sum(), b["schemes"].sum()
            lo, hi = wilson(int(k), int(n))
            rate, value = f"{k / n:.0%} ({lo:.0%}-{hi:.0%})", b["value_detected"].mean()
        acc = b["account_recall"].mean()
        delay = b["median_delay_days"].median()
        out.append(f"| {name} | {b['alerts_per_week'].mean():.0f} | {rate} | {_pct(value)} | {_pct(acc)} | "
                   f"{_pct(b['alert_precision'].mean())} | {delay:.0f} | {b['average_precision'].mean():.3f} |")
    n_banks = bench["seed"].nunique()
    n_sch = len(schemes[schemes["detector"] == "rules"])
    out += ["", f"{n_banks} simulated banks, {n_sch} schemes active in the test weeks. Rates are pooled over "
            "schemes; the other columns are means over banks (delay: median over banks of the per-bank median).", ""]

    out += ["### Paired comparison over banks (schemes detected at capacity)", "", "| comparison | mean difference "
            "| Wilcoxon p |", "|---|---|---|"]
    at = bench[bench["budget"] == cap].pivot(index="seed", columns="detector", values="detection_rate")
    for a, b in (("gbm", "rules"), ("gbm_network", "gbm"), ("isolation_forest", "rules")):
        t = paired_test(at[a].to_numpy(), at[b].to_numpy())
        p = t.get("wilcoxon_p", float("nan"))
        out.append(f"| {DETECTORS[a][0]} vs {DETECTORS[b][0]} | {t['mean_diff']:+.1%} | {p:.3f} |")
    out.append("")

    out += ["### Capacity curve: schemes detected", "", "| alerts/week | " + " | ".join(DETECTORS[d][0] for d in
            DETECTORS) + " |", "|---" * (len(DETECTORS) + 1) + "|"]
    capped = bench[bench["budget"] > 0]
    for budget, g in capped.groupby("budget"):
        k = g.groupby("detector")[["schemes_detected", "schemes"]].sum()
        cells = [_pct(k.loc[d, "schemes_detected"] / k.loc[d, "schemes"]) for d in DETECTORS]
        out.append(f"| {budget} | " + " | ".join(cells) + " |")
    out.append("")

    out += ["### By typology, at capacity", "", "| typology | schemes | " + " | ".join(DETECTORS[d][0] for d in
            DETECTORS) + " |", "|---" * (len(DETECTORS) + 2) + "|"]
    for typ, g in schemes.groupby("typology"):
        cells = [_pct(g.loc[g["detector"] == d, "detected"].mean()) for d in DETECTORS]
        out.append(f"| {TYPO_LABEL[typ]} | {len(g[g['detector'] == 'rules'])} | " + " | ".join(cells) + " |")
    out.append("")
    return out


def generalisation(gen: pd.DataFrame) -> list[str]:
    names = {"rules": "Rules", "isolation_forest": "Isolation forest", "gbm": "GBM, all labels",
             "gbm_unseen": "GBM, typology never labelled"}
    out = ["## E2: typologies the model was never shown", "", "| typology | schemes | " + " | ".join(names.values())
           + " |", "|---" * (len(names) + 2) + "|"]
    g = gen.groupby(["typology", "detector"])[["detected", "schemes"]].sum()
    for typ in gen["typology"].unique():
        n = int(g.loc[(typ, "rules"), "schemes"])
        cells = [_pct(g.loc[(typ, d), "detected"] / n) if n else "-" for d in names]
        out.append(f"| {TYPO_LABEL[typ]} | {n} | " + " | ".join(cells) + " |")
    tot = gen.groupby("detector")[["detected", "schemes"]].sum()
    out.append("| **all** | " + str(int(tot.loc["rules", "schemes"])) + " | " + " | ".join(
        f"**{tot.loc[d, 'detected'] / tot.loc[d, 'schemes']:.0%}**" for d in names) + " |")
    out.append("")
    return out


def label_bias(lb: pd.DataFrame) -> list[str]:
    names = {"all": "All laundering (simulation only)", "rules_found": "Schemes the rules found",
             "random_same_size": "Same number of schemes, at random"}
    out = ["## E3: training on the cases the rules found", "",
           "| training labels | known schemes | training positives | schemes detected | value detected "
           "| laundering accounts alerted |", "|---|---|---|---|---|---|"]
    for k, name in names.items():
        g = lb[lb["labels"] == k]
        out.append(f"| {name} | {g['known_schemes'].mean():.0f} of {g['history_schemes'].mean():.0f} | "
                   f"{g['train_positives'].mean():.0f} | {_pct(g['detection_rate'].mean())} | "
                   f"{_pct(g['value_detected'].mean())} | {_pct(g['account_recall'].mean())} |")
    out += ["", "By typology (mean over banks of the share of test schemes detected):", "",
            "| typology | " + " | ".join(names.values()) + " |", "|---" * (len(names) + 1) + "|"]
    by = lb.groupby("labels")[[c for c in lb.columns if c.startswith("detect_")]].mean()
    for col in by.columns:
        typ = col.removeprefix("detect_")
        out.append(f"| {TYPO_LABEL[typ]} | " + " | ".join(_pct(by.loc[k, col]) for k in names) + " |")
    a = lb[lb["labels"] == "rules_found"].set_index("seed")
    b = lb[lb["labels"] == "random_same_size"].set_index("seed")
    for metric in ("detection_rate", "account_recall"):
        t = paired_test(a[metric].to_numpy(), b.loc[a.index, metric].to_numpy())
        out.append("")
        out.append(f"Rules-found vs random, {metric.replace('_', ' ')}: {t['mean_diff']:+.1%} "
                   f"(Wilcoxon p = {t.get('wilcoxon_p', float('nan')):.3f}, {len(a)} banks).")
    out.append("")
    return out


def ablation(ab: pd.DataFrame) -> list[str]:
    base = ab[ab["removed"] == "none"].set_index("seed")
    out = ["## E4: removing one feature family (stage-1 model)", "",
           "| removed | average precision | change | schemes detected | change |", "|---|---|---|---|---|",
           f"| nothing | {base['average_precision'].mean():.3f} | | {_pct(base['detection_rate'].mean())} | |"]
    rows = []
    for fam, g in ab[ab["removed"] != "none"].groupby("removed"):
        g = g.set_index("seed")
        rows.append((fam, g["average_precision"].mean(),
                     (g["average_precision"] - base.loc[g.index, "average_precision"]).mean(),
                     g["detection_rate"].mean(), (g["detection_rate"] - base.loc[g.index, "detection_rate"]).mean()))
    for fam, ap, dap, dr, ddr in sorted(rows, key=lambda r: r[2]):
        out.append(f"| {fam} | {ap:.3f} | {dap:+.3f} | {_pct(dr)} | {ddr:+.1%} |")
    out.append("")
    return out


def main() -> None:
    bench = pd.read_csv(RESULTS / "e1_benchmark.csv")
    schemes = pd.read_csv(RESULTS / "e1_schemes.csv")
    lines = ["# Results", "", "Generated by `python -m experiments.summarise` from the CSV files in this folder.", ""]
    lines += benchmark(bench, schemes)
    lines += generalisation(pd.read_csv(RESULTS / "e2_generalisation.csv"))
    lines += label_bias(pd.read_csv(RESULTS / "e3_label_bias.csv"))
    lines += ablation(pd.read_csv(RESULTS / "e4_ablation.csv"))
    (RESULTS / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
