"""Shared helpers for the experiments.

Development and tuning used seed 0 only. All reported results use seeds 100-107, which
were not looked at until the experiment code was frozen.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from flowtrace.config import MonitorConfig, SimConfig
from flowtrace.pipeline import Study
from flowtrace.sim import Bank, simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CACHE = ROOT / ".cache" / "banks"
SEEDS = tuple(range(100, 108))
BUDGETS = (10, 20, 30, 50, 80, 120)

log = logging.getLogger("experiments")


def setup_logging(name: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(RESULTS / f"{name}.log", mode="a")],
    )


def bank(seed: int) -> Bank:
    folder = CACHE / f"seed{seed}"
    cfg = SimConfig(seed=seed)
    if (folder / "transactions.parquet").exists():
        return Bank.load(folder, cfg)
    t = time.time()
    b = simulate(cfg)
    b.save(folder)
    log.info("seed %d: simulated %d transactions in %.0fs", seed, len(b.transactions), time.time() - t)
    return b


def study(seed: int, mcfg: MonitorConfig | None = None) -> Study:
    t = time.time()
    s = Study.prepare(bank(seed), mcfg)
    log.info("seed %d: %d account-weeks, features in %.0fs", seed, len(s.fs.frame), time.time() - t)
    return s


def positives_by_typology(s: Study) -> pd.DataFrame:
    """Which typologies make each positive account-week positive."""
    tx = s.bank.transactions
    bad = tx[tx["is_laundering"]]
    typ = s.bank.schemes.set_index("scheme_id")["typology"]
    rows = []
    for col in ("src", "dst"):
        b = bad[bad[col] < s.bank.n_accounts]
        rows.append(pd.DataFrame({"account_id": b[col], "week": b["day"] // 7, "typology": b["scheme_id"].map(typ)}))
    return pd.concat(rows).dropna().drop_duplicates()


def labels_without(s: Study, drop: pd.DataFrame) -> np.ndarray:
    """Frame labels after removing the positives listed in ``drop`` (``account_id, week``).

    An account-week stays positive if it is also laundering for a scheme not dropped.
    """
    f = s.fs.frame[["account_id", "week"]]
    keep = drop.drop_duplicates(["account_id", "week"])
    marked = f.merge(keep.assign(_drop=1), on=["account_id", "week"], how="left")["_drop"].notna().to_numpy()
    return np.where(marked, 0, s.fs.frame["y"].to_numpy())


def write(df: pd.DataFrame, name: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / name, index=False)
    log.info("wrote %s (%d rows)", name, len(df))
