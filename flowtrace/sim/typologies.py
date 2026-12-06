"""Money-laundering typologies injected into the ledger.

Schemes are planned before any transaction is generated, because they need accounts:
freshly opened mule and shell accounts must exist when the legitimate activity is
simulated so that they carry the same everyday cover traffic as everybody else. Recruited
mules are ordinary existing customers who keep living their normal financial lives.

The typologies follow the patterns described in FATF and Egmont Group typology reports:
placement through structured cash, mule networks collecting fraud proceeds, dispersal,
round-tripping, scatter-gather, layering chains, shell-company trade flows and commingling
of illicit cash with a cash-intensive business.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from flowtrace.config import FOREIGN, TYPOLOGIES
from flowtrace.sim.population import Population, add_business, add_person
from flowtrace.sim.world import World, lognormal


@dataclass
class Scheme:
    scheme_id: int
    typology: str
    start: int
    roles: dict[str, list[int]] = field(default_factory=dict)
    amount: float = 0.0

    def members(self) -> list[int]:
        return sorted({a for accs in self.roles.values() for a in accs})


# ====================================================================== planning


class _Recruiter:
    def __init__(self, world: World, pop: Population):
        self.w, self.pop = world, pop
        self.used: list[int] = []

    def mule(self, start: int) -> int:
        """A money mule: about a third are new accounts opened for the purpose, the rest recruited customers."""
        w, rng = self.w, self.w.rng
        if self.used and rng.random() < 0.08:
            return int(rng.choice(self.used))
        if rng.random() < 0.35:
            seg = "student" if rng.random() < 0.5 else "retail"
            acc = add_person(w, seg, open_day=start - int(rng.integers(3, 60)))
            self.pop.current = np.append(self.pop.current, acc)
            if seg == "retail" and rng.random() < 0.5:
                self.pop.employer_of[acc] = -1
            elif seg == "student":
                self.pop.parent_of[acc] = -1
        else:
            cand = self.pop.current[
                [w.accounts[i].segment in ("retail", "student") and w.accounts[i].open_day < start - 30
                 for i in self.pop.current]
            ]
            acc = int(rng.choice(cand))
        self.used.append(acc)
        return acc

    def shell(self, start: int) -> int:
        rng = self.w.rng
        seg = "sme_trade" if rng.random() < 0.6 else "sme_service"
        acc = add_business(self.w, seg, open_day=start - int(rng.integers(10, 90)), shell=True)
        self.pop.business = np.append(self.pop.business, acc)
        return acc

    def business(self, start: int, segments: tuple[str, ...]) -> int:
        w = self.w
        cand = [
            int(b) for b in self.pop.business
            if w.accounts[b].segment in segments and not w.accounts[b].shell and w.accounts[b].open_day < start - 60
        ]
        return int(w.rng.choice(cand))


def plan_schemes(world: World, pop: Population) -> list[Scheme]:
    cfg, rng = world.cfg, world.rng
    n = int(round(cfg.schemes_per_1k_customers * cfg.n_customers / 1000))
    names = list(TYPOLOGIES)
    w = np.array([cfg.typology_weights[t] for t in names])
    kinds = rng.choice(names, n, p=w / w.sum())
    starts = np.sort(rng.integers(0, cfg.n_days - 21, n))
    rec = _Recruiter(world, pop)
    schemes = []
    for sid, (kind, start) in enumerate(zip(kinds, starts, strict=True)):
        s = Scheme(sid, str(kind), int(start))
        _PLANNERS[s.typology](rec, s)
        schemes.append(s)
    return schemes


def _mules(rec, s, k):
    return [rec.mule(s.start) for _ in range(k)]


def _p_structuring(rec, s):
    rng = rec.w.rng
    s.roles["smurf"] = _mules(rec, s, int(rng.integers(2, 6)))
    if rng.random() < 0.7:  # otherwise the smurfs pay an outside collector
        s.roles["collector"] = [rec.shell(s.start) if rng.random() < 0.5 else rec.mule(s.start)]
    else:
        s.roles["collector"] = []


def _p_mule_fan_in(rec, s):
    rng = rec.w.rng
    s.roles["mule"] = _mules(rec, s, int(rng.integers(2, 7)))
    s.roles["collector"] = [rec.mule(s.start)] if rng.random() < 0.4 else []


def _p_fan_out(rec, s):
    rng = rec.w.rng
    s.roles["source"] = [rec.shell(s.start) if rng.random() < 0.6 else rec.mule(s.start)]
    s.roles["recipient"] = _mules(rec, s, int(rng.integers(1, 6)))


def _p_cycle(rec, s):
    rng = rec.w.rng
    k = int(rng.integers(3, 6))
    s.roles["ring"] = [
        rec.shell(s.start) if rng.random() < 0.5 else rec.business(s.start, ("sme_trade", "sme_service"))
        for _ in range(k)
    ]


def _p_scatter_gather(rec, s):
    rng = rec.w.rng
    s.roles["source"] = [rec.shell(s.start)] if rng.random() < 0.5 else []
    s.roles["intermediate"] = _mules(rec, s, int(rng.integers(4, 11)))
    s.roles["sink"] = [rec.shell(s.start) if rng.random() < 0.6 else rec.mule(s.start)]


def _p_layering_chain(rec, s):
    rng = rec.w.rng
    k = int(rng.integers(4, 8))
    s.roles["hop"] = [rec.shell(s.start) if rng.random() < 0.5 else rec.mule(s.start) for _ in range(k)]


def _p_shell_trade(rec, s):
    rng = rec.w.rng
    s.roles["shell"] = [rec.shell(s.start)]
    s.roles["onward_shell"] = [rec.shell(s.start)] if rng.random() < 0.3 else []


def _p_cash_commingling(rec, s):
    rng = rec.w.rng
    s.roles["business"] = [rec.business(s.start, ("sme_cash",))]
    owner = rec.pop.owner_of.get(s.roles["business"][0], -1)
    s.roles["beneficiary"] = [owner] if owner >= 0 and rng.random() < 0.7 else []


_PLANNERS = {
    "structuring": _p_structuring,
    "mule_fan_in": _p_mule_fan_in,
    "fan_out": _p_fan_out,
    "cycle": _p_cycle,
    "scatter_gather": _p_scatter_gather,
    "layering_chain": _p_layering_chain,
    "shell_trade": _p_shell_trade,
    "cash_commingling": _p_cash_commingling,
}


# ====================================================================== execution


class _Exits:
    """Where laundered money leaves the bank."""

    def __init__(self, world: World, ctx):
        self.w, self.ctx = world, ctx
        self.vasp = world.pool("vasp", 12, foreign_share=0.5)

    def foreign_company(self, hr_p: float) -> int:
        rng, cfg = self.w.rng, self.w.cfg
        country = rng.choice(cfg.high_risk_jurisdictions) if rng.random() < hr_p else rng.choice(FOREIGN)
        return int(self.w.new_external("company", str(country))[0])

    def wire_out(self, sid, day, src, amount, hr_p=0.6, dst=None):
        rng = self.w.rng
        dst = self.foreign_company(hr_p) if dst is None else dst
        parts = int(rng.integers(1, 4))
        split = rng.dirichlet(np.ones(parts) * 3) * amount
        self.w.emit(day + np.sort(rng.integers(0, 4, parts)), src, dst, split, "wire", sid)

    def to_vasp(self, sid, day, src, amount):
        self.w.emit(day, src, int(self.w.rng.choice(self.vasp)), amount, "transfer", sid)

    def cash_out(self, sid, day, src, amount):
        """Withdraw in branch-sized amounts below the reporting threshold, day after day."""
        rng = self.w.rng
        cap = self.w.cfg.reporting_threshold
        d = day
        while amount > 50:
            take = min(amount, rng.uniform(0.45, 0.95) * cap)
            self.w.emit(d, src, self.ctx.cash, round(take, -1), "cash", sid)
            amount -= take
            d += int(rng.integers(1, 3))

    def exit(self, sid, day, src, amount, modes=("wire", "vasp", "cash"), p=None):
        mode = self.w.rng.choice(modes, p=p)
        if mode == "wire":
            self.wire_out(sid, day, src, amount)
        elif mode == "vasp":
            self.to_vasp(sid, day, src, amount)
        else:
            self.cash_out(sid, day, src, amount)


def execute_schemes(world: World, ctx, schemes: list[Scheme]) -> None:
    ex = _Exits(world, ctx)
    for s in schemes:
        s.amount = float(np.clip(lognormal(world.rng, 25_000, 0.9), 3_000, 400_000))
        _EXECUTORS[s.typology](world, ex, s)


def _keep(rng, lo, hi):
    return rng.uniform(lo, hi)


def _x_structuring(w: World, ex: _Exits, s: Scheme):
    rng, sid, cap = w.rng, s.scheme_id, w.cfg.reporting_threshold
    window = int(rng.integers(7, 29))
    collector = s.roles["collector"][0] if s.roles["collector"] else int(rng.choice(ex.ctx.persons))
    received = {}
    total = 0.0
    for smurf in s.roles["smurf"]:
        n = int(rng.integers(2, 7))
        days = s.start + np.sort(rng.choice(window, n, replace=False))
        near = rng.random() < 0.4  # some gangs hug the threshold, most stay well under it
        amounts = np.round(rng.uniform(0.8, 0.995, n) * cap if near else rng.uniform(2000, 7000, n), -1)
        w.emit(days, ex.ctx.cash, smurf, amounts, "cash", sid)
        lag = rng.integers(0, 5, n)
        fwd = amounts * rng.uniform(0.85, 1.0, n)
        w.emit(days + lag, smurf, collector, fwd, "transfer", sid)
        for d, a in zip(days + lag, fwd, strict=True):
            received[int(d) // 7] = received.get(int(d) // 7, 0.0) + a
        total += amounts.sum()
    s.amount = total
    if s.roles["collector"]:
        for week, amount in sorted(received.items()):
            ex.wire_out(sid, week * 7 + 6 + int(rng.integers(0, 3)), collector, amount * _keep(rng, 0.95, 0.99))


def _x_mule_fan_in(w: World, ex: _Exits, s: Scheme):
    rng, sid = w.rng, s.scheme_id
    span = int(rng.integers(7, 22))
    n_victims = int(rng.integers(5, 31))
    victims = w.new_external("person", "HOME", n_victims)
    pays = np.repeat(victims, rng.integers(1, 3, n_victims))
    amounts = np.clip(lognormal(rng, 600, 0.8, pays.size), 80, 4000)
    days = s.start + rng.integers(0, span, pays.size)
    mules = np.array(s.roles["mule"])
    to = rng.choice(mules, pays.size)
    w.emit(days, pays, to, amounts, "transfer", sid)
    s.amount = float(amounts.sum())
    collector = s.roles["collector"][0] if s.roles["collector"] else None
    mode = "collector" if collector is not None else rng.choice(["vasp", "cash", "wire"], p=[0.55, 0.3, 0.15])
    coll_in = {}
    for m in mules:
        sel = to == m
        for d in np.unique(days[sel]):
            amt = amounts[sel & (days == d)].sum() * _keep(rng, 0.7, 0.95)
            fd = int(d) + int(rng.integers(0, 5))
            if mode == "collector":
                w.emit(fd, int(m), collector, amt, "transfer", sid)
                coll_in[fd] = coll_in.get(fd, 0.0) + amt
            else:
                ex.exit(sid, fd, int(m), amt, modes=(str(mode),))
    for d, amt in sorted(coll_in.items()):
        ex.exit(sid, d + int(rng.integers(0, 3)), collector, amt * 0.97, modes=("vasp", "wire"), p=[0.7, 0.3])


def _x_fan_out(w: World, ex: _Exits, s: Scheme):
    rng, sid = w.rng, s.scheme_id
    src = s.roles["source"][0]
    total = float(np.clip(s.amount, 15_000, 250_000))
    s.amount = total
    sender = ex.foreign_company(0.5)
    parts = int(rng.integers(1, 4))
    in_days = s.start + np.sort(rng.integers(0, 6, parts))
    w.emit(in_days, sender, src, rng.dirichlet(np.ones(parts) * 4) * total, "wire", sid)
    budget = total * _keep(rng, 0.9, 0.97)
    internal = list(s.roles["recipient"])
    n_ext = int(rng.integers(6, 20))
    externals = list(w.new_external("person", "HOME", n_ext))
    first = int(in_days.max()) + 1
    span = int(rng.integers(4, 15))
    while budget > 500:
        amt = min(budget, rng.uniform(1000, 7000))
        dst = int(rng.choice(internal)) if rng.random() < 0.3 else int(rng.choice(externals))
        d = first + int(rng.integers(0, span))
        w.emit(d, src, dst, amt, "transfer", sid)
        if dst in internal:
            ex.exit(sid, d + int(rng.integers(0, 3)), dst, amt * _keep(rng, 0.9, 0.98), modes=("cash", "vasp"))
        budget -= amt


def _x_cycle(w: World, ex: _Exits, s: Scheme):
    rng, sid = w.rng, s.scheme_id
    ring = list(s.roles["ring"])
    if rng.random() < 0.4:
        ring.insert(int(rng.integers(1, len(ring))), ex.foreign_company(0.5))
    amount = round(float(np.clip(s.amount, 10_000, 150_000)), -3)
    s.amount = amount
    day = s.start
    for _ in range(int(rng.integers(2, 5))):
        a = amount * rng.uniform(0.8, 1.2)
        for i in range(len(ring)):
            src, dst = ring[i], ring[(i + 1) % len(ring)]
            ch = "transfer" if src < w.n_accounts and dst < w.n_accounts else "wire"
            w.emit(day, src, dst, round(a, -2), ch, sid)
            a *= 1 - rng.uniform(0.005, 0.03)
            day += int(rng.integers(1, 5))
        day += int(rng.integers(3, 11))


def _x_scatter_gather(w: World, ex: _Exits, s: Scheme):
    rng, sid = w.rng, s.scheme_id
    total = float(np.clip(s.amount, 20_000, 200_000))
    s.amount = total
    if s.roles["source"]:
        src, ch = s.roles["source"][0], "transfer"
        w.emit(s.start - int(rng.integers(1, 4)), ex.foreign_company(0.5), src, total * 1.02, "wire", sid)
    else:
        src, ch = ex.foreign_company(0.5), "wire"
    sink = s.roles["sink"][0]
    mids = s.roles["intermediate"]
    legs = rng.dirichlet(np.ones(len(mids)) * 8) * total
    got = 0.0
    last = s.start
    for m, leg in zip(mids, legs, strict=True):
        d = s.start + int(rng.integers(0, 4))
        w.emit(d, src, m, leg, ch, sid)
        fd = d + int(rng.integers(0, 6))
        amt = leg * _keep(rng, 0.85, 0.98)
        w.emit(fd, m, sink, amt, "transfer", sid)
        got += amt
        last = max(last, fd)
    ex.exit(sid, last + int(rng.integers(1, 6)), sink, got * 0.97, modes=("wire", "cash"), p=[0.6, 0.4])


def _x_layering_chain(w: World, ex: _Exits, s: Scheme):
    rng, sid = w.rng, s.scheme_id
    hops = s.roles["hop"]
    amount = float(np.clip(s.amount, 15_000, 250_000))
    s.amount = amount
    if rng.random() < 0.5:
        w.emit(s.start, ex.foreign_company(0.5), hops[0], amount, "wire", sid)
    else:
        w.emit(s.start, int(rng.choice(ex.ctx.companies)), hops[0], amount, "transfer", sid)
    day = s.start
    for a, b in zip(hops[:-1], hops[1:], strict=True):
        amount *= _keep(rng, 0.9, 0.99)
        parts = int(rng.integers(1, 4))
        day += int(rng.integers(1, 7))
        w.emit(day + rng.integers(0, 2, parts), a, b, rng.dirichlet(np.ones(parts) * 4) * amount, "transfer", sid)
    ex.exit(sid, day + int(rng.integers(1, 4)), hops[-1], amount * 0.98, modes=("wire", "vasp"))


def _x_shell_trade(w: World, ex: _Exits, s: Scheme):
    rng, sid = w.rng, s.scheme_id
    shell = s.roles["shell"][0]
    senders = [ex.foreign_company(0.7) for _ in range(int(rng.integers(1, 4)))]
    outs = [ex.foreign_company(0.4) for _ in range(int(rng.integers(1, 4)))] + list(s.roles["onward_shell"])
    weeks = int(rng.integers(6, 15))
    n = int(rng.integers(4, 11))
    days = s.start + np.sort(rng.integers(0, weeks * 7, n))
    amounts = rng.integers(2, 16, n) * 5000.0
    w.emit(days, rng.choice(senders, n), shell, amounts, "wire", sid)
    s.amount = float(amounts.sum())
    for d, a in zip(days, amounts, strict=True):
        dst = int(rng.choice(outs))
        fd = int(d) + int(rng.integers(1, 6))
        paid = round(a * _keep(rng, 0.9, 0.98), -2)
        if dst < w.n_accounts:
            w.emit(fd, shell, dst, paid, "transfer", sid)
            ex.wire_out(sid, fd + int(rng.integers(1, 4)), dst, paid * 0.98, hr_p=0.5)
        else:
            w.emit(fd, shell, dst, paid, "wire", sid)


def _x_cash_commingling(w: World, ex: _Exits, s: Scheme):
    rng, sid, cap = w.rng, s.scheme_id, w.cfg.reporting_threshold
    biz = s.roles["business"][0]
    daily = w.accounts[biz].income / 26.0
    weeks = int(rng.integers(4, 13))
    out = s.roles["beneficiary"][0] if s.roles["beneficiary"] else None
    supplier = ex.foreign_company(0.4)
    total = 0.0
    for k in range(weeks):
        week0 = s.start + 7 * k
        n = int(rng.integers(2, 5))
        days = week0 + np.sort(rng.choice(6, n, replace=False))
        amounts = np.round(np.minimum(rng.uniform(0.6, 1.6, n) * daily * 1.2, 0.97 * cap), -1)
        w.emit(days, ex.ctx.cash, biz, amounts, "cash", sid)
        moved = amounts.sum() * _keep(rng, 0.8, 0.95)
        total += amounts.sum()
        pay_day = week0 + 7 + int(rng.integers(0, 3))
        if out is not None:
            w.emit(pay_day, biz, out, round(moved, -2), "transfer", sid)
        else:
            w.emit(pay_day, biz, supplier, round(moved, -2), "wire", sid)
    s.amount = total


_EXECUTORS = {
    "structuring": _x_structuring,
    "mule_fan_in": _x_mule_fan_in,
    "fan_out": _x_fan_out,
    "cycle": _x_cycle,
    "scatter_gather": _x_scatter_gather,
    "layering_chain": _x_layering_chain,
    "shell_trade": _x_shell_trade,
    "cash_commingling": _x_cash_commingling,
}
