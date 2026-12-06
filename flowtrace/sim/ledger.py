"""Simulate a bank and return its ledger with ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from flowtrace.config import SimConfig
from flowtrace.sim.legit import generate_legit
from flowtrace.sim.population import build_population
from flowtrace.sim.typologies import execute_schemes, plan_schemes
from flowtrace.sim.world import World


@dataclass
class Bank:
    """A simulated bank.

    ``transactions`` is what a monitoring system sees, plus the truth columns
    ``is_laundering`` and ``scheme_id``. ``schemes`` and ``members`` are the truth used
    for evaluation only.
    """

    cfg: SimConfig
    transactions: pd.DataFrame
    accounts: pd.DataFrame
    nodes: pd.DataFrame
    schemes: pd.DataFrame
    members: pd.DataFrame

    @property
    def n_accounts(self) -> int:
        return len(self.accounts)

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("transactions", "accounts", "nodes", "schemes", "members"):
            getattr(self, name).to_parquet(folder / f"{name}.parquet", index=False)

    @classmethod
    def load(cls, folder: str | Path, cfg: SimConfig | None = None) -> Bank:
        folder = Path(folder)
        tables = {n: pd.read_parquet(folder / f"{n}.parquet")
                  for n in ("transactions", "accounts", "nodes", "schemes", "members")}
        return cls(cfg=cfg or SimConfig(), **tables)


def simulate(cfg: SimConfig | None = None) -> Bank:
    cfg = cfg or SimConfig()
    world = World(cfg, np.random.default_rng(cfg.seed))
    pop = build_population(world)
    schemes = plan_schemes(world, pop)
    world.freeze()
    ctx = generate_legit(world, pop)
    execute_schemes(world, ctx, schemes)

    tx = world.ledger()
    accounts = world.accounts_frame()
    # nothing moves through an account before it is opened
    open_day = accounts["open_day"].to_numpy()
    n = len(accounts)
    src, dst, day = tx["src"].to_numpy(), tx["dst"].to_numpy(), tx["day"].to_numpy()
    early = (src < n) & (day < open_day[np.minimum(src, n - 1)])
    early |= (dst < n) & (day < open_day[np.minimum(dst, n - 1)])
    tx = tx[~early | tx["is_laundering"].to_numpy()].reset_index(drop=True)
    tx["txn_id"] = np.arange(len(tx))

    members = _members(tx, schemes, n)
    sch = pd.DataFrame(
        {
            "scheme_id": [s.scheme_id for s in schemes],
            "typology": [s.typology for s in schemes],
            "amount": [round(s.amount, 2) for s in schemes],
        }
    )
    span = tx[tx["is_laundering"]].groupby("scheme_id")["day"].agg(start_day="min", end_day="max")
    sch = sch.merge(span, left_on="scheme_id", right_index=True, how="inner")
    sch["n_accounts"] = sch["scheme_id"].map(members.groupby("scheme_id").size()).fillna(0).astype(int)
    sch = sch[sch["n_accounts"] > 0].reset_index(drop=True)
    return Bank(cfg, tx, accounts, world.nodes_frame(), sch, members)


def _members(tx: pd.DataFrame, schemes, n_accounts: int) -> pd.DataFrame:
    """Internal accounts that took part in each scheme, with their role and active days."""
    bad = tx[tx["is_laundering"]]
    rows = pd.concat(
        [bad[["scheme_id", "src", "day"]].rename(columns={"src": "account_id"}),
         bad[["scheme_id", "dst", "day"]].rename(columns={"dst": "account_id"})]
    )
    rows = rows[rows["account_id"] < n_accounts]
    m = rows.groupby(["scheme_id", "account_id"])["day"].agg(first_day="min", last_day="max").reset_index()
    role = {(s.scheme_id, a): r for s in schemes for r, accs in s.roles.items() for a in accs}
    m["role"] = [role.get((s, a), "unknown") for s, a in zip(m["scheme_id"], m["account_id"], strict=True)]
    typ = {s.scheme_id: s.typology for s in schemes}
    m["typology"] = m["scheme_id"].map(typ)
    return m
