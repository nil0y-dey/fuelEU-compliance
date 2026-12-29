"""Joint equilibrium of the FuelEU pool market and the renewable-fuel market.

Each year two prices clear: the pool price p_t (surplus sold into pools = deficits bought from
pools) and the renewable-fuel premium multiplier mu_t (fleet renewable demand = supply from the
biofuel curve plus e-fuel). Ships hold perfect foresight of both price paths; idiosyncratic risk
averages out over the fleet, so the paths are deterministic.

Ship heterogeneity: 14 types from the MRV panel, weighted by their 2025 ship counts. Each type is
split into N_CLASSES equal-weight classes of renewable cost, c = c_mean * exp(omega) with
omega ~ N(-s^2/2, s^2), at type-specific quantile offsets so that switching prices do not coincide
across types; each class is paired with an intensity from the type's own distribution (classes in
reverse order). Choices are logit-smoothed (LOGIT_B for the renewable share, LOGIT_BANK for the
bank/sell and buy/pay/borrow choices, both in EUR/GJ of median energy).

Solution: tatonnement on both price paths with adaptive steps. A change in mu_t carries the pool
price with the marginal renewable cost; the pool margin is then corrected by its own excess demand.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from .params import B_GRID, B_GRID_12, G_BIO, YEARS, C_BIO, Market, Rules, ShipType, ship_types, penalty_per_t
from .renewables import RenewableMarket, ets_saving
from .ship_dp_fast import FastShipDP

GRID = dict(nB=18, nA=10, nq=7)   # bank, borrowing and energy-quadrature grid sizes
SPREAD = 0.10                     # renewable-cost spread s, calibrated to the 2025 pool price
N_CLASSES = 5                     # renewable-cost classes per ship type
N_SIM = 400                       # simulated ships per class
LOGIT_B = 0.02                    # EUR/GJ, renewable-share choice
LOGIT_BANK = 0.05                 # EUR/GJ, bank/sell and buy/pay/borrow choices
SHARES = B_GRID                   # renewable shares a ship can choose
TOL = 0.03                        # market-clearing tolerance (relative pool gap, log renewable gap)
STEP_YEARS = (2043, 2047)         # years around the 2045 limit step where supply moves in steps


def set_numerics(n_classes=5, n_sim=400, logit_scale=1.0, coarse_shares=False):
    """Numerical settings; called before every scenario, so defaults are restored each time."""
    global N_CLASSES, N_SIM, LOGIT_B, LOGIT_BANK, SHARES
    N_CLASSES, N_SIM = int(n_classes), int(n_sim)
    LOGIT_B, LOGIT_BANK = 0.02 * logit_scale, 0.05 * logit_scale
    SHARES = B_GRID_12 if coarse_shares else B_GRID


@dataclass
class Equilibrium:
    prices: np.ndarray
    fleet: pd.DataFrame          # fleet outcomes by year
    by_type: pd.DataFrame        # outcomes by year and ship class
    converged: bool
    iterations: int


def cost_classes(st: ShipType, spread: float, offset: float = 0.5) -> list[tuple[ShipType, float]]:
    """Split a ship type into N_CLASSES equal-weight renewable-cost classes at quantiles
    (j + offset) / N_CLASSES, each paired with an intensity from the type's distribution."""
    q = (np.arange(N_CLASSES) + offset) / N_CLASSES
    omega = norm.ppf(q, loc=-spread ** 2 / 2, scale=spread) if spread > 0 else np.zeros(N_CLASSES)
    out = []
    for j, w in enumerate(omega):
        g0 = st.g0
        if st.g0_quantiles:
            g0 = float(np.interp(q[N_CLASSES - 1 - j], np.linspace(0, 1, 101), st.g0_quantiles))
        out.append((replace(st, name=f"{st.name}_c{j}", c_bio=st.c_bio * np.exp(w), g0=g0),
                    st.n_ships / N_CLASSES))
    return out


def fleet_classes(market: Market, spread: float = SPREAD, types=None):
    """All ship classes with their weights; with persistent access loss, a fixed share of each
    class never uses pools."""
    types = types or ship_types()
    offsets = (np.arange(len(types)) + 0.5) / len(types)
    classes = [c for st, o in zip(types, offsets) for c in cost_classes(st, spread, o)]
    if market.access_persistent:
        th = market.access_loss
        classes = ([(replace(st, access_override=0.0), w * (1 - th)) for st, w in classes]
                   + [(replace(st, name=st.name + "_na", access_override=1.0), w * th) for st, w in classes])
    return classes


def fleet_types(lng_factor=1.0):
    """The ship types with the number of LNG ships multiplied by `lng_factor`. The number of ships on fuel oil
    changes in proportion, so that the total number of ships stays the same."""
    types = ship_types()
    if lng_factor == 1.0:
        return types
    lng = sum(st.n_ships for st in types if st.name.startswith("lng"))
    oil = sum(st.n_ships for st in types) - lng
    factor = {True: lng_factor, False: 1 - (lng_factor - 1) * lng / oil}
    return [replace(st, n_ships=st.n_ships * factor[st.name.startswith("lng")]) for st in types]


def _solve_class(args):
    st, weight, market, rules, seed, n_sim, logit_b, logit_bank, shares = args
    dp = FastShipDP(st, market, rules, logit_b=logit_b, logit_bank=logit_bank, b_grid=shares, **GRID)
    sim = dp.simulate(dp.solve(), n_ships=n_sim, seed=seed)
    sim["type"], cost_class = st.name.rsplit("_c", 1)
    sim["cost_class"] = int(cost_class.split("_")[0]) + 1        # 1 = lowest fuel cost
    sim["weight"] = weight
    return sim


def simulate_ships(market, rules, spread=SPREAD):
    """Individual ships of all classes at given prices: one row per ship and year, with the class weight."""
    out = []
    for i, (st, weight) in enumerate(fleet_classes(market, spread)):
        dp, ships = FastShipDP(st, market, rules, logit_b=LOGIT_B, logit_bank=LOGIT_BANK, b_grid=SHARES, **GRID), []
        dp.simulate(dp.solve(), n_ships=N_SIM, seed=i, ships=ships)
        name, cost_class = st.name.rsplit("_c", 1)
        out.append(pd.concat(ships).assign(type=name, cost_class=int(cost_class.split("_")[0]) + 1, weight=weight / N_SIM))
    return pd.concat(out, ignore_index=True)


def run_all(classes, market, rules, workers=None, seed0=0):
    jobs = [(st, w, market, rules, seed0 + i, N_SIM, LOGIT_B, LOGIT_BANK, SHARES)
            for i, (st, w) in enumerate(classes)]
    workers = workers or os.cpu_count() or 1
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            sims = list(ex.map(_solve_class, jobs))
    else:
        sims = [_solve_class(j) for j in jobs]
    return pd.concat(sims, ignore_index=True)


SUM_COLS = ["cost_bio", "cost_ets", "cost_fee", "cost_pool_net", "cost_intermediation", "cost_penalty",
            "energy_GJ", "bio_abate_t", "borrow_t", "bio_GJ", "gap_t", "payer_repeat",
            "payer_earlier", "bought_after_penalty_t", "escal_paid"]


def aggregate(sim: pd.DataFrame) -> pd.DataFrame:
    w = sim.weight
    g = sim.assign(S=sim.sold_t * w, D=sim.bought_t * w,
                   **{c + "_w": sim[c] * w for c in ["mean_b", "share_in_pool", "share_pay", "share_borrow",
                                                     "mean_bank_t"] + SUM_COLS})
    f = g.groupby("year").agg(supply_t=("S", "sum"), demand_t=("D", "sum"), ships=("weight", "sum"),
                              b=("mean_b_w", "sum"), pool=("share_in_pool_w", "sum"),
                              pay=("share_pay_w", "sum"), borrow=("share_borrow_w", "sum"),
                              bank_t=("mean_bank_t_w", "sum"),
                              **{c: (c + "_w", "sum") for c in SUM_COLS})
    for c in ["b", "pool", "pay", "borrow"]:
        f[c] = f[c] / f.ships
    return f.rename(columns={"b": "mean_bio_share", "pool": "share_in_pool", "pay": "share_pay",
                             "borrow": "share_borrow", "bank_t": "fleet_bank_t"})


def solve_equilibrium(market=None, rules=None, renew: RenewableMarket = None, p0=None, m0=None, spread=SPREAD,
                      types=None, max_iter=30, step=0.5, verbose=True, workers=None, checkpoint=None):
    """Price paths at which the pool market clears every year (relative gap < TOL) and renewable
    demand equals supply (|log gap| < TOL, or the premium sits at the e-fuel cost).

    Stopping: full clearing; or, after at least 12 iterations, all markets outside STEP_YEARS
    cleared and the 2040-2050 abatement gap changed by less than 1% over three iterations (supply in
    the step years moves in discrete steps, so no price clears it exactly); or max_iter."""
    market = market or Market()
    rules = rules or Rules()
    classes = fleet_classes(market, spread, types)
    T = len(YEARS)
    p = np.array(p0 if p0 is not None else market.pool_price, float)
    m = np.array(m0 if m0 is not None else market.ren_mult, float)
    if renew is not None and renew.efuel_K is None:
        m = np.minimum(m, renew.cap_mult)
    real = 1.0 if rules.penalty_indexed else (1 + market.inflation) ** -(YEARS - 2025)
    p_max = float(penalty_per_t(91.5, 0)) * real * 2.0 - market.phi
    if market.efuel_mult is not None:        # a ship on biofuel only pays a much higher penalty per tonne in 2050
        p_max = float(penalty_per_t(G_BIO, 5)) * real - market.phi
    s_ets = ets_saving(market.ets_price)
    outside = (YEARS < STEP_YEARS[0]) | (YEARS > STEP_YEARS[1])
    post = (YEARS >= 2040) & (YEARS <= 2050)
    steps, bsteps = np.full(T, step), np.full(T, 0.3)
    last_gap, last_b, bgap, hist = np.zeros(T), np.zeros(T), np.zeros(T), []
    for it in range(1, max_iter + 1):
        sim = run_all(classes, replace(market, pool_price=p, ren_mult=m), rules, workers)
        f = aggregate(sim)
        gap = ((f.demand_t - f.supply_t) / (f.demand_t + f.supply_t + 1e-9)).to_numpy()
        if renew is not None:
            q = f.bio_GJ.to_numpy()
            if renew.efuel_K is None:
                at_cap = (m >= renew.cap_mult * 0.999) & (q >= renew.q_bar * renew.cap_mult ** renew.eps)
                bgap = np.where(at_cap, 0.0,
                                np.clip(np.log(np.maximum(q, 1.0) / (renew.q_bar * m ** renew.eps)), -1.5, 1.5))
            else:
                bgap = np.clip(np.log(np.maximum(q, 1.0) / renew.q_supply(m)), -1.5, 1.5)
        if checkpoint is not None:
            pd.DataFrame({"year": YEARS, "price": p, "ren_mult": m, "gap": gap, "ren_gap": bgap}).to_csv(
                checkpoint, index=False)
        if verbose:
            print(f"iter {it:2d}  max pool gap {np.abs(gap).max():.3f} ({YEARS[np.abs(gap).argmax()]})  "
                  f"max renewable gap {np.abs(bgap).max():.3f}  price 2025 {p[0]:.0f}, 2030 {p[5]:.0f}, "
                  f"2040 {p[15]:.0f}, 2045 {p[20]:.0f}, 2050 {p[25]:.0f}", flush=True)
        done = np.abs(gap).max() < TOL and np.abs(bgap).max() < TOL
        hist.append(f.gap_t[post].sum())
        stable = (it >= 12 and np.abs(gap[outside]).max() < TOL and np.abs(bgap).max() < 0.10
                  and max(abs(h / hist[-1] - 1) for h in hist[-4:-1]) < 0.01)
        if done or stable or it == max_iter:
            if verbose and stable and not done:
                print("stopped: markets outside the step years cleared, abatement gap stable", flush=True)
            break
        flip = np.sign(gap) * np.sign(last_gap) < 0
        steps = np.where(flip, steps / 2, np.minimum(steps * 1.2, step))
        bflip = np.sign(bgap) * np.sign(last_b) < 0
        bsteps = np.where(bflip, bsteps / 2, np.minimum(bsteps * 1.2, 0.5))
        last_gap, last_b = gap, bgap
        if renew is not None:
            m_new = m * np.exp(bsteps * bgap)
            m_new = np.minimum(m_new, renew.cap_mult) if renew.efuel_K is None else np.minimum(m_new, 20.0)
            ratio = np.maximum(m_new * C_BIO - s_ets, 1.0) / np.maximum(m * C_BIO - s_ets, 1.0)
            p, m = p * ratio, m_new
        p = np.clip(p * np.exp(steps * gap), 1.0, p_max)
    return Equilibrium(p, f.assign(price=p, gap=gap, ren_mult=m, ren_gap=bgap), sim, bool(done), it)
