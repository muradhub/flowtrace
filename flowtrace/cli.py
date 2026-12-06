"""Command line: simulate a bank, run monitoring on it, write the alert queue and case files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from flowtrace.config import MonitorConfig, SimConfig


def _simulate(args) -> None:
    from flowtrace.sim import simulate

    bank = simulate(SimConfig(seed=args.seed, n_customers=args.customers))
    bank.save(args.out)
    tx = bank.transactions
    print(f"{len(tx):,} transactions, {bank.n_accounts:,} accounts, {len(bank.schemes)} laundering schemes "
          f"({tx['is_laundering'].sum():,} laundering transactions) -> {args.out}")


def _monitor(args) -> None:
    from flowtrace.model import Detector
    from flowtrace.pipeline import Study
    from flowtrace.report import alert_reasons, write_case_report
    from flowtrace.sim import Bank
    from flowtrace.triage import group_cases

    mcfg = MonitorConfig(alerts_per_week=args.capacity)
    bank = Bank.load(args.bank)
    study = Study.prepare(bank, mcfg)
    print(f"features: {len(study.fs.frame):,} account-weeks x {len(study.fs.feature_names)} features")

    det = Detector().fit(study.fs, study.train, study.valid)
    scores = det.score(study.fs)
    alerts = study.alerts(scores)
    alerts = group_cases(alerts, study.fs.links)
    alerts = alert_reasons(det, study.fs, alerts)

    rules = study.alerts(study.rule_scores(), rules=True)
    summary = {"model": study.evaluate(alerts).summary, "rules": study.evaluate(rules).summary}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    alerts.drop(columns="reasons").to_csv(out / "alerts.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    keys = ("alerts_per_week", "alert_precision", "detection_rate", "value_detected", "account_recall",
            "median_delay_days")
    print(pd.DataFrame(summary).loc[list(keys)].round(3).to_string())

    sizes = alerts.groupby("case_id").agg(n=("account_id", "size"), score=("score", "max"))
    for case_id in sizes.sort_values(["n", "score"], ascending=False).index[: args.cases]:
        path = write_case_report(alerts[alerts["case_id"] == case_id], bank.transactions, bank.accounts,
                                 bank.nodes, out / "cases", bank.cfg.start_date)
        print(f"case file: {path}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="flowtrace", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="simulate a bank ledger with laundering schemes")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--customers", type=int, default=SimConfig.n_customers)
    s.add_argument("--out", default="data/bank")
    s.set_defaults(func=_simulate)
    m = sub.add_parser("monitor", help="train the detector, alert on the test weeks, write case files")
    m.add_argument("--bank", default="data/bank")
    m.add_argument("--capacity", type=int, default=MonitorConfig.alerts_per_week, help="alerts per week")
    m.add_argument("--cases", type=int, default=3, help="number of case files to write")
    m.add_argument("--out", default="out")
    m.set_defaults(func=_monitor)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
