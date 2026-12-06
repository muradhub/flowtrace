import numpy as np
import pandas as pd

from flowtrace.config import TYPOLOGIES, SimConfig
from flowtrace.sim import simulate
from flowtrace.sim.world import World, month_days


def test_same_seed_same_ledger():
    cfg = SimConfig(seed=3, n_customers=150, n_days=56, schemes_per_1k_customers=30)
    a, b = simulate(cfg).transactions, simulate(cfg).transactions
    pd.testing.assert_frame_equal(a, b)


def test_ledger_is_consistent(bank):
    tx, acc = bank.transactions, bank.accounts
    assert (tx["amount"] > 0).all()
    assert tx["ts"].is_monotonic_increasing
    assert tx["txn_id"].is_unique
    assert set(tx["channel"].cat.categories) == {"card", "cash", "transfer", "wire", "direct_debit"}
    assert (tx["day"] < bank.cfg.n_days).all()
    # nothing moves through an account before it is opened
    n = len(acc)
    for col in ("src", "dst"):
        internal = tx[tx[col] < n]
        assert (internal["day"].to_numpy() >= acc["open_day"].to_numpy()[internal[col].to_numpy()]).all()
    # every node referenced by a transaction exists
    assert tx[["src", "dst"]].max().max() < len(bank.nodes)


def test_truth_tables_agree_with_ledger(bank):
    tx, m, s = bank.transactions, bank.members, bank.schemes
    assert tx["is_laundering"].equals(tx["scheme_id"] >= 0)
    assert set(m["scheme_id"]) <= set(s["scheme_id"])
    assert (m["account_id"] < bank.n_accounts).all()
    for row in s.itertuples():
        days = tx.loc[tx["scheme_id"] == row.scheme_id, "day"]
        assert days.min() == row.start_day and days.max() == row.end_day
    assert set(s["typology"]) <= set(TYPOLOGIES) and s["typology"].nunique() >= 6


def test_structuring_stays_under_threshold(bank):
    tx = bank.transactions
    ids = bank.schemes.loc[bank.schemes["typology"] == "structuring", "scheme_id"]
    deposits = tx[tx["scheme_id"].isin(ids) & (tx["channel"] == "cash") & (tx["dst"] < bank.n_accounts)]
    assert len(deposits) > 0
    assert (deposits["amount"] < bank.cfg.reporting_threshold).all()


def test_hard_negatives_exist(bank):
    """Honest customers must also cross the lines the rules draw, or the problem is too easy."""
    tx, n = bank.transactions, bank.n_accounts
    legit = tx[~tx["is_laundering"]]
    hr = bank.nodes.loc[bank.nodes["country"].isin(bank.cfg.high_risk_jurisdictions), "node_id"]
    assert (legit["channel"].eq("wire") & legit["dst"].isin(hr)).sum() > 10
    near = legit["channel"].eq("cash") & legit["dst"].lt(n) & legit["amount"].between(8000, 9999)
    assert near.sum() > 0
    vasp = bank.nodes.loc[bank.nodes["kind"] == "vasp", "node_id"]
    assert legit["dst"].isin(vasp).sum() > 10


def test_month_days_and_emit_broadcasting():
    cfg = SimConfig(n_days=70, start_date="2025-01-06")
    d = month_days(cfg, 1)
    assert list(d) == [26, 54]  # 1 Feb and 1 Mar 2025
    w = World(cfg, np.random.default_rng(0))
    w.freeze()
    w.emit(np.array([], dtype=int), 1, 2, 10.0, "transfer")
    w.emit([1, 2, 3], 1, 2, 10.0, "transfer")
    w.emit(5, 1, 2, -1.0, "transfer")  # dropped: not a positive amount
    w.emit(500, 1, 2, 10.0, "transfer")  # dropped: outside the horizon
    assert len(w.ledger()) == 3
