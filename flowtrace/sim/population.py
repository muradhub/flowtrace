"""Customers, accounts and the relationships that drive legitimate activity."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from flowtrace.config import FOREIGN
from flowtrace.sim.world import INCOME, PERSONAL_SEGMENTS, World, lognormal

KYC_BASE = {
    "retail": (0.85, 0.13, 0.02),
    "freelancer": (0.7, 0.27, 0.03),
    "student": (0.9, 0.09, 0.01),
    "remitter": (0.45, 0.45, 0.10),
    "landlord": (0.75, 0.22, 0.03),
    "sme_cash": (0.35, 0.50, 0.15),
    "sme_trade": (0.30, 0.50, 0.20),
    "sme_service": (0.60, 0.35, 0.05),
    "corporate": (0.55, 0.38, 0.07),
}
EMPLOYEES = {"sme_cash": 5, "sme_trade": 8, "sme_service": 10, "corporate": 120}


@dataclass
class Population:
    """Relationships between accounts. ``-1`` means "an external counterparty"."""

    current: np.ndarray = field(default_factory=lambda: np.empty(0, int))  # personal current accounts
    business: np.ndarray = field(default_factory=lambda: np.empty(0, int))
    savings_of: dict[int, int] = field(default_factory=dict)
    employer_of: dict[int, int] = field(default_factory=dict)
    landlord_of: dict[int, int] = field(default_factory=dict)
    parent_of: dict[int, int] = field(default_factory=dict)
    owner_of: dict[int, int] = field(default_factory=dict)
    friends: np.ndarray = field(default_factory=lambda: np.empty((0, 2), int))


def _open_day(world: World, new: bool) -> int:
    rng = world.rng
    if new:
        return int(rng.integers(0, world.cfg.n_days - 28))
    return -int(rng.integers(60, 5000))


def _kyc(rng: np.random.Generator, segment: str) -> str:
    return str(rng.choice(["low", "medium", "high"], p=KYC_BASE[segment]))


def add_person(world: World, segment: str, new: bool | None = None, open_day: int | None = None) -> int:
    rng = world.rng
    if new is None:
        new = rng.random() < world.cfg.new_account_rate
    median, sigma = INCOME[segment]
    income = float(lognormal(rng, median, sigma))
    country = "HOME" if rng.random() > 0.03 else str(rng.choice(FOREIGN))  # a few non-residents
    kyc = _kyc(rng, segment)
    if country != "HOME" and kyc == "low":
        kyc = "medium"
    return world.add_account(
        customer_id=world.n_accounts,
        segment=segment,
        kind="current",
        open_day=open_day if open_day is not None else _open_day(world, new),
        income=income,
        declared_turnover=float(income * lognormal(rng, 1.15, 0.3)),
        kyc_risk=kyc,
        country=country,
    )


def add_business(
    world: World, segment: str, new: bool | None = None, open_day: int | None = None, shell: bool = False
) -> int:
    rng = world.rng
    if new is None:
        new = rng.random() < world.cfg.new_account_rate
    median, sigma = INCOME[segment]
    revenue = float(lognormal(rng, median, sigma))
    declared = revenue * float(lognormal(rng, 1.0, 0.35))
    if shell:
        # a shell declares a modest, plausible business at onboarding
        revenue = float(lognormal(rng, 6000.0, 0.5))
        declared = float(lognormal(rng, 60_000.0, 0.7))  # declares enough to cover the flows to come
    return world.add_account(
        customer_id=world.n_accounts,
        segment=segment,
        kind="business",
        open_day=open_day if open_day is not None else _open_day(world, new),
        income=revenue,
        declared_turnover=declared,
        kyc_risk="low" if shell else _kyc(rng, segment),
        shell=shell,
    )


def build_population(world: World) -> Population:
    """Create the legitimate customer base and its relationships."""
    cfg, rng = world.cfg, world.rng
    segments = list(cfg.segment_shares)
    shares = np.array([cfg.segment_shares[s] for s in segments])
    seg_of_customer = rng.choice(segments, size=cfg.n_customers, p=shares / shares.sum())

    pop = Population()
    current, business = [], []
    for seg in seg_of_customer:
        if seg in PERSONAL_SEGMENTS:
            acc = add_person(world, seg)
            current.append(acc)
            if seg in ("retail", "landlord") and rng.random() < 0.3:
                a = world.accounts[acc]
                sav = world.add_account(
                    customer_id=a.customer_id,
                    segment=seg,
                    kind="savings",
                    open_day=a.open_day,
                    income=0.0,
                    declared_turnover=a.declared_turnover * 0.3,
                    kyc_risk=a.kyc_risk,
                    country=a.country,
                )
                pop.savings_of[acc] = sav
        else:
            business.append(add_business(world, seg))
    pop.current = np.array(current)
    pop.business = np.array(business)
    _relationships(world, pop)
    return pop


def _relationships(world: World, pop: Population) -> None:
    rng = world.rng
    acc = world.accounts
    seg = np.array([acc[i].segment for i in pop.current])
    biz_seg = np.array([acc[i].segment for i in pop.business])

    # employment: internal employers weighted by their typical head-count
    weights = np.array([EMPLOYEES[s] for s in biz_seg], dtype=float)
    weights /= weights.sum()
    for i, s in zip(pop.current, seg, strict=True):
        if s in ("retail", "remitter", "landlord") and rng.random() < 0.9:
            pop.employer_of[int(i)] = int(rng.choice(pop.business, p=weights)) if rng.random() < 0.5 else -1

    # tenants of internal landlords; everybody else who rents pays an external landlord
    landlords = pop.current[seg == "landlord"]
    for i, s in zip(pop.current, seg, strict=True):
        if s in ("retail", "remitter", "freelancer") and rng.random() < 0.45:
            internal = landlords.size and rng.random() < 0.25
            pop.landlord_of[int(i)] = int(rng.choice(landlords)) if internal else -1

    # students are supported by a parent, sometimes a customer of the bank
    adults = pop.current[seg == "retail"]
    for i in pop.current[seg == "student"]:
        pop.parent_of[int(i)] = int(rng.choice(adults)) if rng.random() < 0.4 else -1

    # business owners draw money into a personal account, sometimes with this bank
    for b in pop.business:
        if acc[b].segment != "corporate":
            pop.owner_of[int(b)] = int(rng.choice(adults)) if rng.random() < 0.5 else -1

    # friendship graph among private customers (used for P2P payments)
    personal = pop.current[np.isin(seg, ("retail", "freelancer", "student", "landlord", "remitter"))]
    n_edges = int(len(personal) * world.cfg.p2p_degree / 2)
    a = rng.choice(personal, n_edges)
    b = rng.choice(personal, n_edges)
    keep = a != b
    pop.friends = np.unique(np.sort(np.stack([a[keep], b[keep]], axis=1), axis=1), axis=0)
