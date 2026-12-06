"""The simulated bank: customers, accounts, external counterparties and a transaction buffer.

Node ids are integers. Internal accounts (the bank's own, the only ones that can be
monitored) come first, ``0 .. n_accounts-1``; external counterparties follow. External
nodes are created on demand and typed, so the pipeline can tell a card merchant from a
foreign company or a crypto exchange.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from flowtrace.config import FOREIGN, HOME, SimConfig

CHANNELS = ("card", "cash", "transfer", "wire", "direct_debit")
CH = {name: i for i, name in enumerate(CHANNELS)}

PERSONAL_SEGMENTS = ("retail", "freelancer", "student", "remitter", "landlord")
BUSINESS_SEGMENTS = ("sme_cash", "sme_trade", "sme_service", "corporate")

# median monthly income (persons) or revenue (businesses) and its log-sd
INCOME = {
    "retail": (1600.0, 0.45),
    "freelancer": (2400.0, 0.6),
    "student": (450.0, 0.35),
    "remitter": (1300.0, 0.3),
    "landlord": (2200.0, 0.4),
    "sme_cash": (28_000.0, 0.6),
    "sme_trade": (120_000.0, 0.8),
    "sme_service": (40_000.0, 0.6),
    "corporate": (1_200_000.0, 0.7),
}


@dataclass
class Account:
    customer_id: int
    segment: str
    kind: str  # current | savings | business
    open_day: int
    income: float  # monthly salary/allowance (persons) or revenue (businesses)
    declared_turnover: float  # monthly turnover declared at onboarding (KYC)
    kyc_risk: str
    country: str = HOME
    shell: bool = False  # truth only: an account opened to launder, with no real business


@dataclass
class World:
    cfg: SimConfig
    rng: np.random.Generator
    accounts: list[Account] = field(default_factory=list)
    ext_kind: list[str] = field(default_factory=list)
    ext_country: list[str] = field(default_factory=list)
    _chunks: list[tuple] = field(default_factory=list)
    _ext_pools: dict = field(default_factory=dict)
    frozen: bool = False

    # ------------------------------------------------------------------ accounts
    def add_account(self, **kw) -> int:
        if self.frozen:
            raise RuntimeError("accounts must be created before external nodes")
        self.accounts.append(Account(**kw))
        return len(self.accounts) - 1

    @property
    def n_accounts(self) -> int:
        return len(self.accounts)

    def freeze(self) -> None:
        """Fix the account id range; external nodes are numbered after it."""
        self.frozen = True

    # ------------------------------------------------------------------ external nodes
    def new_external(self, kind: str, country: str = HOME, n: int = 1) -> np.ndarray:
        if not self.frozen:
            raise RuntimeError("freeze the account list before creating external nodes")
        start = self.n_accounts + len(self.ext_kind)
        self.ext_kind.extend([kind] * n)
        self.ext_country.extend([country] * n)
        return np.arange(start, start + n)

    def pool(self, kind: str, size: int, foreign_share: float = 0.0) -> np.ndarray:
        """A fixed pool of external counterparties of one kind, created on first use."""
        if kind not in self._ext_pools:
            n_foreign = int(round(size * foreign_share))
            ids = [self.new_external(kind, HOME, size - n_foreign)]
            for _ in range(n_foreign):
                ids.append(self.new_external(kind, str(self.rng.choice(FOREIGN))))
            self._ext_pools[kind] = np.concatenate(ids)
        return self._ext_pools[kind]

    def node_country(self, node: int) -> str:
        if node < self.n_accounts:
            return self.accounts[node].country
        return self.ext_country[node - self.n_accounts]

    # ------------------------------------------------------------------ transactions
    def emit(self, day, src, dst, amount, channel: str, scheme: int = -1, sec=None) -> None:
        """Buffer a batch of transactions (scalars broadcast)."""
        sizes = [np.size(x) for x in (day, src, dst, amount) if np.ndim(x) > 0]
        if any(s == 0 for s in sizes):
            return
        day = np.atleast_1d(np.asarray(day, dtype=np.int64))
        n = max(sizes, default=1)
        day = np.broadcast_to(day, n)
        src = np.broadcast_to(np.asarray(src, dtype=np.int64), n)
        dst = np.broadcast_to(np.asarray(dst, dtype=np.int64), n)
        amount = np.broadcast_to(np.asarray(amount, dtype=np.float64), n)
        if sec is None:
            # business hours, a little skewed towards the middle of the day
            sec = (self.rng.beta(2.2, 2.2, n) * 15 + 7) * 3600
        sec = np.broadcast_to(np.asarray(sec, dtype=np.int64), n)
        keep = (day >= 0) & (day < self.cfg.n_days) & (amount > 0)
        if keep.any():
            self._chunks.append(
                (day[keep], sec[keep], src[keep], dst[keep], np.round(amount[keep], 2), CH[channel], scheme)
            )

    def ledger(self) -> pd.DataFrame:
        cols = {k: [] for k in ("day", "sec", "src", "dst", "amount", "channel", "scheme_id")}
        for day, sec, src, dst, amt, ch, scheme in self._chunks:
            cols["day"].append(day)
            cols["sec"].append(sec)
            cols["src"].append(src)
            cols["dst"].append(dst)
            cols["amount"].append(amt)
            cols["channel"].append(np.full(day.size, ch, dtype=np.int8))
            cols["scheme_id"].append(np.full(day.size, scheme, dtype=np.int32))
        df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
        df["channel"] = pd.Categorical.from_codes(df["channel"], CHANNELS)
        df = df.sort_values(["day", "sec"], kind="stable").reset_index(drop=True)
        start = pd.Timestamp(self.cfg.start_date)
        df.insert(0, "ts", start + pd.to_timedelta(df["day"], unit="D") + pd.to_timedelta(df["sec"], unit="s"))
        df.insert(0, "txn_id", np.arange(len(df), dtype=np.int64))
        df = df.drop(columns="sec")
        df["is_laundering"] = df["scheme_id"] >= 0
        return df

    # ------------------------------------------------------------------ tables
    def accounts_frame(self) -> pd.DataFrame:
        df = pd.DataFrame([a.__dict__ for a in self.accounts])
        df.insert(0, "account_id", np.arange(len(df)))
        return df

    def nodes_frame(self) -> pd.DataFrame:
        acc = self.accounts_frame()
        internal = pd.DataFrame(
            {"node_id": acc["account_id"], "internal": True, "kind": acc["kind"], "country": acc["country"]}
        )
        external = pd.DataFrame(
            {
                "node_id": np.arange(self.n_accounts, self.n_accounts + len(self.ext_kind)),
                "internal": False,
                "kind": self.ext_kind,
                "country": self.ext_country,
            }
        )
        return pd.concat([internal, external], ignore_index=True)


def month_days(cfg: SimConfig, day_of_month: int) -> np.ndarray:
    """Day indices (from the simulation start) of a given day of each calendar month."""
    start = pd.Timestamp(cfg.start_date)
    end = start + pd.Timedelta(days=cfg.n_days)
    months = pd.date_range(start.to_period("M").to_timestamp(), end, freq="MS")
    dom = np.clip(day_of_month, 1, 28)
    days = np.array([(m + pd.Timedelta(days=int(dom) - 1) - start).days for m in months])
    return days[(days >= 0) & (days < cfg.n_days)]


def lognormal(rng: np.random.Generator, median, sigma, size=None) -> np.ndarray:
    return np.asarray(median) * np.exp(sigma * rng.standard_normal(size))
