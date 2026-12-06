"""Legitimate customer behaviour.

The point of this module is the hard negatives. A monitoring system is judged on how it
treats the large volume of honest activity that looks like laundering on paper: payroll
fan-out, landlords collecting many rents, wholesalers forwarding money to suppliers within
days, remittances to high-risk corridors, property sales followed by large purchases,
restaurants depositing cash just under the reporting threshold, friends paying each other
back in a cycle.
"""

from __future__ import annotations

import numpy as np

from flowtrace.config import FOREIGN, HOME
from flowtrace.sim.population import EMPLOYEES, Population
from flowtrace.sim.world import World, lognormal, month_days

CASH = "cash_desk"


def generate_legit(world: World, pop: Population) -> Context:
    """Emit all legitimate transactions of the horizon into ``world``."""
    ctx = Context(world)
    _card_spend(world, pop, ctx)
    _salaries(world, pop, ctx)
    _rent(world, pop, ctx)
    _bills_and_cash(world, pop, ctx)
    _p2p(world, pop)
    _savings(world, pop, ctx)
    _remittances(world, pop, ctx)
    _students(world, pop, ctx)
    _large_life_events(world, pop, ctx)
    _crypto(world, pop, ctx)
    _freelancers(world, pop, ctx)
    _private_cash_sales(world, pop, ctx)
    for b in pop.business:
        acc = world.accounts[b]
        _startup_capital(world, int(b), ctx)
        if acc.shell:
            _shell_cover(world, int(b), ctx)
        elif acc.segment == "sme_cash":
            _cash_business(world, pop, int(b), ctx)
        elif acc.segment == "sme_trade":
            _trading_business(world, pop, int(b), ctx)
        elif acc.segment == "sme_service":
            _service_business(world, pop, int(b), ctx)
        else:
            _corporate(world, pop, int(b), ctx)
    return ctx


class Context:
    """Shared external counterparties and per-customer fixed choices."""

    def __init__(self, world: World):
        self.w = world
        rng = world.rng
        self.cash = int(world.new_external(CASH)[0])
        self.tax = int(world.new_external("tax_authority")[0])
        self.bank_fees = int(world.new_external("bank_fees")[0])
        self.mortgage = int(world.new_external("mortgage_lender")[0])
        self.merchants = world.pool("merchant", 3000)
        ranks = np.arange(1, self.merchants.size + 1)
        self.merchant_p = 1.0 / ranks**0.9
        self.merchant_p /= self.merchant_p.sum()
        self.acquirers = world.pool("card_acquirer", 4)
        self.utilities = world.pool("utility", 25)
        self.employers = world.pool("employer", 600)
        self.landlords = world.pool("landlord", 2500)
        self.persons = world.pool("person", 8000, foreign_share=0.05)
        self.companies = world.pool("company", 4000, foreign_share=0.12)
        self.dealers = world.pool("dealer", 150)
        self.vasp = world.pool("vasp", 12, foreign_share=0.5)
        self.foreign_companies = np.array(
            [i for i in self.companies if world.node_country(int(i)) != HOME], dtype=np.int64
        )
        self.payday = {}
        self.rng = rng

    def ext_payday(self, node: int) -> int:
        if node not in self.payday:
            self.payday[node] = int(self.rng.choice([1, 25, 26, 27, 28]))
        return self.payday[node]

    def foreign_person(self, high_risk_share: float) -> int:
        rng, cfg = self.rng, self.w.cfg
        country = rng.choice(cfg.high_risk_jurisdictions) if rng.random() < high_risk_share else rng.choice(FOREIGN)
        return int(self.w.new_external("person", str(country))[0])


def _active_from(world: World, acc: int) -> int:
    return max(world.accounts[acc].open_day, 0)


def _months(world: World, dom: int, acc: int) -> np.ndarray:
    d = month_days(world.cfg, dom)
    return d[d >= _active_from(world, acc)]


def _jitter(rng, days, lo=0, hi=2):
    return days + rng.integers(lo, hi + 1, np.size(days))


# ---------------------------------------------------------------------- persons


def _card_spend(world: World, pop: Population, ctx: Context) -> None:
    rng, cfg = world.rng, world.cfg
    acc = pop.current
    income = np.array([world.accounts[i].income for i in acc])
    start = np.array([_active_from(world, i) for i in acc])
    student = np.array([world.accounts[i].segment == "student" for i in acc])
    rate = cfg.card_rate * (income / 1600.0) ** 0.3 * np.where(student, 0.8, 1.0)
    counts = rng.poisson(rate * (cfg.n_days - start))
    src = np.repeat(acc, counts)
    day = np.repeat(start, counts) + (rng.random(counts.sum()) * np.repeat(cfg.n_days - start, counts)).astype(int)
    scale = np.repeat((income / 1600.0) ** 0.5, counts)
    amount = np.clip(lognormal(rng, 18.0 * scale, 1.0), 1.0, 2500.0)
    dst = rng.choice(ctx.merchants, src.size, p=ctx.merchant_p)
    world.emit(day, src, dst, amount, "card")


def _salaries(world: World, pop: Population, ctx: Context) -> None:
    rng = world.rng
    ext_employer = {}
    for person, employer in pop.employer_of.items():
        if employer < 0:
            employer = ext_employer.setdefault(person, int(rng.choice(ctx.employers)))
        payday = ctx.ext_payday(employer)
        days = _months(world, payday, person)
        amount = world.accounts[person].income * (1 + 0.03 * rng.standard_normal(days.size))
        world.emit(days, employer, person, amount, "transfer")


def _rent(world: World, pop: Population, ctx: Context) -> None:
    rng = world.rng
    for tenant, landlord in pop.landlord_of.items():
        if landlord < 0:
            landlord = int(rng.choice(ctx.landlords))
        rent = round(world.accounts[tenant].income * rng.uniform(0.22, 0.38), -1)
        days = _jitter(rng, _months(world, int(rng.integers(1, 4)), tenant), 0, 3)
        world.emit(days, tenant, landlord, rent, "transfer")
    # internal landlords also let flats to people who bank elsewhere, and pay a mortgage
    for landlord in pop.current:
        if world.accounts[landlord].segment != "landlord":
            continue
        n_ext = int(rng.integers(2, 7))
        tenants = rng.choice(ctx.persons, n_ext, replace=False)
        rents = np.round(rng.uniform(350, 950, n_ext), -1)
        total = 0.0
        for t, r in zip(tenants, rents, strict=True):
            days = _jitter(rng, _months(world, int(rng.integers(1, 6)), landlord), 0, 4)
            world.emit(days, t, landlord, r, "transfer")
            total += r
        world.emit(_months(world, 15, landlord), landlord, ctx.mortgage, round(0.35 * total, 2), "direct_debit")


def _bills_and_cash(world: World, pop: Population, ctx: Context) -> None:
    rng, cfg = world.rng, world.cfg
    for person in pop.current:
        a = world.accounts[person]
        for util in rng.choice(ctx.utilities, int(rng.integers(2, 5)), replace=False):
            days = _months(world, int(rng.integers(8, 21)), person)
            world.emit(days, person, util, lognormal(rng, 55.0, 0.5, days.size), "direct_debit")
        start = _active_from(world, person)
        n = rng.poisson((2.0 if a.segment == "student" else 2.8) * (cfg.n_days - start) / 30.4)
        days = rng.integers(start, cfg.n_days, n)
        amounts = rng.choice([20, 50, 100, 150, 200, 300, 500], n, p=[0.1, 0.25, 0.25, 0.1, 0.15, 0.1, 0.05])
        world.emit(days, person, ctx.cash, amounts * (1 + (a.income > 3000)), "cash")
        if rng.random() < 0.15:  # some people pay in cash: tips, sold items, side jobs
            n = rng.poisson(0.7 * (cfg.n_days - start) / 30.4)
            world.emit(rng.integers(start, cfg.n_days, n), ctx.cash, person, lognormal(rng, 300, 0.8, n), "cash")


def _p2p(world: World, pop: Population) -> None:
    rng, cfg = world.rng, world.cfg
    edges = pop.friends
    n = rng.poisson(0.35 * cfg.n_days / 30.4, len(edges))
    e = np.repeat(np.arange(len(edges)), n)
    flip = rng.random(e.size) < 0.5
    src = np.where(flip, edges[e, 0], edges[e, 1])
    dst = np.where(flip, edges[e, 1], edges[e, 0])
    world.emit(rng.integers(0, cfg.n_days, e.size), src, dst, lognormal(rng, 35.0, 0.9, e.size), "transfer")
    # occasional loans between friends, repaid later: legitimate two-node cycles
    loans = np.flatnonzero(rng.random(len(edges)) < 0.06)
    for k in loans:
        a, b = edges[k] if rng.random() < 0.5 else edges[k][::-1]
        amount = round(rng.uniform(300, 3500), -1)
        day = int(rng.integers(0, cfg.n_days))
        world.emit(day, a, b, amount, "transfer")
        parts = int(rng.integers(1, 3))
        for j in range(parts):
            world.emit(day + int(rng.integers(5, 45)) + 15 * j, b, a, amount / parts, "transfer")


def _savings(world: World, pop: Population, ctx: Context) -> None:
    rng = world.rng
    for cur, sav in pop.savings_of.items():
        inc = world.accounts[cur].income
        days = _jitter(rng, _months(world, 28, cur), 1, 5)
        world.emit(days, cur, sav, inc * rng.uniform(0.08, 0.25, days.size), "transfer")
        back = days[rng.random(days.size) < 0.15]
        world.emit(back + rng.integers(3, 20, back.size), sav, cur, inc * rng.uniform(0.2, 0.8, back.size), "transfer")


def _remittances(world: World, pop: Population, ctx: Context) -> None:
    rng = world.rng
    for person in pop.current:
        a = world.accounts[person]
        if a.segment != "remitter":
            continue
        family = ctx.foreign_person(high_risk_share=0.35)
        days = _jitter(rng, _months(world, 28, person), 1, 4)
        world.emit(days, person, family, a.income * rng.uniform(0.3, 0.6, days.size), "wire")


def _students(world: World, pop: Population, ctx: Context) -> None:
    rng = world.rng
    for student, parent in pop.parent_of.items():
        if parent < 0:
            parent = int(rng.choice(ctx.persons))
        days = _months(world, int(rng.integers(1, 29)), student)
        world.emit(days, parent, student, world.accounts[student].income * rng.uniform(0.9, 1.1), "transfer")
        if rng.random() < 0.4:
            employer = int(rng.choice(ctx.employers))
            days = _months(world, ctx.ext_payday(employer), student)
            world.emit(days, employer, student, rng.uniform(250, 700) * np.ones(days.size), "transfer")


def _large_life_events(world: World, pop: Population, ctx: Context) -> None:
    """Property sales, inheritances and car purchases: big, fast, honest money movements."""
    rng, cfg = world.rng, world.cfg
    for person in pop.current:
        a = world.accounts[person]
        if a.segment not in ("retail", "freelancer", "landlord", "remitter"):
            continue
        start = _active_from(world, person)
        if start >= cfg.n_days - 30:
            continue
        if rng.random() < 0.08:
            day = int(rng.integers(start, cfg.n_days - 5))
            amount = round(float(lognormal(rng, 45_000, 0.7)), -2)
            if rng.random() < 0.35:  # inheritance or sale abroad
                src, ch = int(rng.choice(ctx.foreign_companies)), "wire"
            else:
                src, ch = int(rng.choice(np.concatenate([ctx.persons[:2000], ctx.companies[:500]]))), "transfer"
            world.emit(day, src, person, amount, ch)
            remaining = amount * rng.uniform(0.7, 1.0)
            quick = rng.random() < 0.4  # a purchase that was waiting for the money
            for _ in range(int(rng.integers(1, 4))):
                part = remaining * rng.uniform(0.4, 1.0)
                remaining -= part
                lag = int(rng.integers(0, 4)) if quick else int(rng.integers(1, 25))
                world.emit(day + lag, person, int(rng.choice(ctx.companies)), part, "transfer")
        if rng.random() < 0.04:
            day = int(rng.integers(start, cfg.n_days))
            world.emit(day, person, int(rng.choice(ctx.dealers)), round(rng.uniform(8000, 40000), -2), "transfer")


def _crypto(world: World, pop: Population, ctx: Context) -> None:
    """Ordinary customers buying and selling crypto-assets through an exchange."""
    rng, cfg = world.rng, world.cfg
    for person in pop.current:
        if world.accounts[person].segment == "student" or rng.random() > 0.09:
            continue
        start = _active_from(world, person)
        exchange = int(rng.choice(ctx.vasp))
        n = rng.poisson(1.2 * (cfg.n_days - start) / 30.4)
        world.emit(rng.integers(start, cfg.n_days, n), person, exchange,
                   np.clip(lognormal(rng, 250, 1.1, n), 20, 15_000), "transfer")
        n = rng.poisson(0.3 * (cfg.n_days - start) / 30.4)
        world.emit(rng.integers(start, cfg.n_days, n), exchange, person,
                   np.clip(lognormal(rng, 600, 1.1, n), 20, 30_000), "transfer")


def _freelancers(world: World, pop: Population, ctx: Context) -> None:
    """Self-employed people paid by many different clients: legitimate fan-in."""
    rng, cfg = world.rng, world.cfg
    for person in pop.current:
        a = world.accounts[person]
        if a.segment != "freelancer":
            continue
        start = _active_from(world, person)
        months = (cfg.n_days - start) / 30.4
        n_clients = int(rng.integers(5, 60))
        clients = rng.choice(np.concatenate([ctx.persons, ctx.companies]), n_clients, replace=False)
        n = rng.poisson(rng.uniform(6, 30) * months)
        amounts = a.income / 12 * lognormal(rng, 1.0, 0.8, n)
        world.emit(rng.integers(start, cfg.n_days, n), rng.choice(clients, n), person, amounts, "transfer")
        world.emit(_months(world, 20, person), person, ctx.tax, 0.15 * a.income, "transfer")
        if person in pop.savings_of:
            continue
        days = _months(world, 28, person)
        world.emit(days, person, int(rng.choice(ctx.persons)), a.income * rng.uniform(0.1, 0.4, days.size),
                   "transfer")


def _private_cash_sales(world: World, pop: Population, ctx: Context) -> None:
    """Someone sells a car or furniture for cash and pays it in: big, honest cash deposits."""
    rng, cfg, cap = world.rng, world.cfg, world.cfg.reporting_threshold
    for person in pop.current:
        if rng.random() > 0.025:
            continue
        start = _active_from(world, person)
        day = int(rng.integers(start, cfg.n_days))
        total = rng.uniform(3000, 25_000)
        n = int(np.ceil(total / cap)) + int(rng.random() < 0.3)
        world.emit(day + np.arange(n) * int(rng.integers(0, 3)), ctx.cash, person, round(total / n, -1), "cash")


def _startup_capital(world: World, biz: int, ctx: Context) -> None:
    """New companies receive their capital and spend much of it within weeks."""
    rng = world.rng
    a = world.accounts[biz]
    if a.open_day < 0 or a.shell:
        return
    capital = round(float(lognormal(rng, 3 * a.income, 0.6)), -3)
    world.emit(a.open_day + int(rng.integers(0, 10)), int(rng.choice(ctx.persons)), biz, capital, "transfer")
    n = int(rng.integers(3, 10))
    days = a.open_day + rng.integers(3, 50, n)
    world.emit(days, biz, rng.choice(ctx.companies, n), rng.dirichlet(np.ones(n)) * capital * 0.8, "transfer")


# ---------------------------------------------------------------------- businesses


def _staff_payroll(world: World, biz: int, ctx: Context, n_staff: int, salary: float) -> None:
    """Salaries to employees who bank elsewhere (internal employees are paid in ``_salaries``)."""
    rng = world.rng
    if n_staff <= 0:
        return
    staff = rng.choice(ctx.persons, n_staff, replace=False)
    pay = lognormal(rng, salary, 0.3, n_staff)
    for day in _months(world, ctx.ext_payday(biz), biz):
        world.emit(day, biz, staff, pay, "transfer")


def _overheads(world: World, pop: Population, biz: int, ctx: Context, revenue: float) -> None:
    rng = world.rng
    landlord = int(rng.choice(ctx.landlords))
    world.emit(_months(world, int(rng.integers(1, 6)), biz), biz, landlord, round(0.07 * revenue, -1), "transfer")
    world.emit(_months(world, 20, biz), biz, ctx.tax, 0.06 * revenue * rng.uniform(0.8, 1.2), "transfer")
    world.emit(_months(world, 1, biz), biz, ctx.bank_fees, rng.uniform(15, 60), "direct_debit")
    owner = pop.owner_of.get(biz, -2)
    if owner != -2:
        if owner < 0:
            owner = int(rng.choice(ctx.persons))
        days = _months(world, int(rng.integers(25, 29)), biz)
        world.emit(days, biz, owner, round(0.04 * revenue, -2) * rng.uniform(0.8, 1.2, days.size), "transfer")


def _suppliers(world: World, pop: Population, ctx: Context, k: int, internal_share: float) -> np.ndarray:
    rng = world.rng
    trade = pop.business[[world.accounts[b].segment == "sme_trade" for b in pop.business]]
    out = []
    for _ in range(k):
        if trade.size and rng.random() < internal_share:
            out.append(int(rng.choice(trade)))
        else:
            out.append(int(rng.choice(ctx.companies)))
    return np.array(out)


def _cash_business(world: World, pop: Population, biz: int, ctx: Context) -> None:
    rng, cfg = world.rng, world.cfg
    a = world.accounts[biz]
    R = a.income
    cash_share = rng.uniform(0.2, 0.6)
    acquirer = int(rng.choice(ctx.acquirers))
    deposit_at = rng.uniform(1500, 11000) * (R / 28_000) ** 0.5
    start = _active_from(world, biz)
    days = np.arange(start, cfg.n_days)
    weekday = days % 7
    open_days = days[weekday != 6]
    factor = np.where(np.isin(open_days % 7, (4, 5)), 1.3, 1.0)
    daily = R / 26.0 * factor * lognormal(rng, 1.0, 0.3, open_days.size)
    world.emit(open_days + 1, acquirer, biz, (1 - cash_share) * daily * 0.985, "transfer")
    till, dep_days, dep_amt = 0.0, [], []
    for d, takings in zip(open_days, cash_share * daily, strict=True):
        till += takings
        if till >= deposit_at or (d % 7 == 5 and till > 300):
            dep_days.append(d)
            dep_amt.append(round(till, -1))
            till = 0.0
    world.emit(np.array(dep_days), ctx.cash, biz, np.array(dep_amt), "cash")
    suppliers = _suppliers(world, pop, ctx, int(rng.integers(3, 9)), internal_share=0.3)
    pay_day = int(rng.integers(0, 5))
    weeks = np.arange(start + (pay_day - start) % 7, cfg.n_days, 7)
    world.emit(weeks, biz, rng.choice(suppliers, weeks.size), 0.45 * R / 4.33 * lognormal(rng, 1, 0.2, weeks.size),
               "transfer")
    _staff_payroll(world, biz, ctx, int(rng.poisson(EMPLOYEES["sme_cash"] * 0.6)), 1100)
    _overheads(world, pop, biz, ctx, R)


def _trading_business(world: World, pop: Population, biz: int, ctx: Context) -> None:
    """Wholesalers forward most of what they receive to suppliers within days."""
    rng, cfg = world.rng, world.cfg
    R = world.accounts[biz].income
    start = _active_from(world, biz)
    months = (cfg.n_days - start) / 30.4
    n_in = rng.poisson(30 * months)
    in_days = rng.integers(start, cfg.n_days, n_in)
    in_amt = R / 30.0 * lognormal(rng, 1.0, 0.6, n_in)
    exporter = rng.random() < 0.3
    foreign_in = rng.random(n_in) < (0.5 if exporter else 0.0)
    customers = rng.choice(ctx.companies, n_in)
    world.emit(in_days[~foreign_in], customers[~foreign_in], biz, in_amt[~foreign_in], "transfer")
    world.emit(in_days[foreign_in], rng.choice(ctx.foreign_companies, foreign_in.sum()), biz, in_amt[foreign_in],
               "wire")
    importer = rng.random() < 0.6
    hr_partner = rng.random() < 0.3
    n_sup = int(rng.integers(3, 12))
    if importer:
        sup = np.array([
            int(world.new_external("company", str(rng.choice(cfg.high_risk_jurisdictions if hr_partner and j == 0
                                                             else FOREIGN)))[0])
            for j in range(n_sup)
        ])
    else:
        sup = _suppliers(world, pop, ctx, n_sup, internal_share=0.15)
    fwd = rng.random(n_in) < 0.7
    out_days = in_days[fwd] + rng.integers(1, 11, fwd.sum())
    out_amt = in_amt[fwd] * rng.uniform(0.6, 0.9, fwd.sum())
    world.emit(out_days, biz, rng.choice(sup, fwd.sum()), out_amt, "wire" if importer else "transfer")
    _staff_payroll(world, biz, ctx, int(rng.poisson(EMPLOYEES["sme_trade"] * 0.6)), 1500)
    _overheads(world, pop, biz, ctx, 0.3 * R)


def _service_business(world: World, pop: Population, biz: int, ctx: Context) -> None:
    rng, cfg = world.rng, world.cfg
    R = world.accounts[biz].income
    start = _active_from(world, biz)
    n_in = rng.poisson(12 * (cfg.n_days - start) / 30.4)
    clients = np.concatenate([ctx.companies, pop.business])
    world.emit(rng.integers(start, cfg.n_days, n_in), rng.choice(clients, n_in), biz,
               R / 12 * lognormal(rng, 1.0, 0.5, n_in), "transfer")
    _staff_payroll(world, biz, ctx, int(rng.poisson(EMPLOYEES["sme_service"] * 0.6)), 1900)
    sup = _suppliers(world, pop, ctx, int(rng.integers(2, 6)), internal_share=0.1)
    n_out = rng.poisson(4 * (cfg.n_days - start) / 30.4)
    world.emit(rng.integers(start, cfg.n_days, n_out), biz, rng.choice(sup, n_out),
               0.15 * R / 4 * lognormal(rng, 1.0, 0.5, n_out), "transfer")
    _overheads(world, pop, biz, ctx, R)


def _corporate(world: World, pop: Population, biz: int, ctx: Context) -> None:
    rng, cfg = world.rng, world.cfg
    R = world.accounts[biz].income
    start = _active_from(world, biz)
    months = (cfg.n_days - start) / 30.4
    n_in = rng.poisson(150 * months)
    foreign = rng.random(n_in) < 0.15
    amt = R / 150 * lognormal(rng, 1.0, 0.9, n_in)
    days = rng.integers(start, cfg.n_days, n_in)
    world.emit(days[~foreign], rng.choice(np.concatenate([ctx.companies, pop.business]), (~foreign).sum()), biz,
               amt[~foreign], "transfer")
    world.emit(days[foreign], rng.choice(ctx.foreign_companies, foreign.sum()), biz, amt[foreign], "wire")
    n_out = rng.poisson(90 * months)
    foreign = rng.random(n_out) < 0.25
    amt = 0.55 * R / 90 * lognormal(rng, 1.0, 0.9, n_out)
    days = rng.integers(start, cfg.n_days, n_out)
    world.emit(days[~foreign], biz, rng.choice(ctx.companies, (~foreign).sum()), amt[~foreign], "transfer")
    world.emit(days[foreign], biz, rng.choice(ctx.foreign_companies, foreign.sum()), amt[foreign], "wire")
    _staff_payroll(world, biz, ctx, int(rng.poisson(EMPLOYEES["corporate"] * 0.7)), 2100)
    _overheads(world, pop, biz, ctx, 0.25 * R)


def _shell_cover(world: World, biz: int, ctx: Context) -> None:
    """A shell company keeps up just enough activity to look alive."""
    rng = world.rng
    world.emit(_months(world, 1, biz), biz, ctx.bank_fees, 25.0, "direct_debit")
    _staff_payroll(world, biz, ctx, int(rng.integers(0, 4)), 1200)
    world.emit(_months(world, int(rng.integers(1, 6)), biz), biz, int(rng.choice(ctx.landlords)),
               round(rng.uniform(300, 1500), -1), "transfer")
    start = _active_from(world, biz)
    n = rng.poisson(1.5 * (world.cfg.n_days - start) / 30.4)
    days = rng.integers(start, world.cfg.n_days, n)
    world.emit(days, biz, rng.choice(ctx.companies, n), lognormal(rng, 400, 0.7, n), "transfer")
    n = rng.poisson(1.0 * (world.cfg.n_days - start) / 30.4)
    days = rng.integers(start, world.cfg.n_days, n)
    world.emit(days, rng.choice(ctx.companies, n), biz, lognormal(rng, 900, 0.7, n), "transfer")
