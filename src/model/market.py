"""Pool market equilibrium across ship types (docs/model_spec.md, section 9).

Each year's pool price clears the market: surplus sold into pools = deficit bought from pools,
summed over the 14 ship types (weighted by their 2025 ship counts). Ships form rational
expectations about the whole price path; we find it by damped price adjustment (tatonnement):
solve every ship class at the current path, simulate, raise prices where demand exceeds supply.

Ships within a type differ in biofuel cost (bunkering access): c_bio = mean x exp(omega),
omega ~ N(-s^2/2, s^2), approximated by N_CLASSES equal-weight classes; within a class the biofuel
choice and the sell-or-bank choice are logits (scales LOGIT_B, LOGIT_BANK in EUR/GJ), so fleet supply
responds smoothly to prices. Exit hazards differ by ship group (from the data), which also spreads
the banking thresholds. The spread s is calibrated so
the 2025 price matches the observed ~EUR 208/tCO2eq (calibrate_spread below).

Run from the repository root:
    python -m src.model.market               # calibrated equilibrium (about 10 min on 2 cores)
    python -m src.model.market --calibrate   # redo the calibration of spread and pool fee (about 1 h)
Results are written to data/processed/equilibrium_fleet.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import os
import numpy as np
import pandas as pd
from scipy.stats import norm

from .params import YEARS, C_BIO, TTW_CO2_FOSSIL, Market, Rules, ShipType, ship_types, penalty_per_t
from .renewables import RenewableMarket
from .ship_dp import ShipDP

GRID = dict(nB=18, nA=10, nq=7)       # coarser grids than the single-ship check, for speed
N_SIM = 400                           # simulated ships per class
N_CLASSES = 5                         # biofuel-cost classes per type
QUANTILES = (np.arange(N_CLASSES) + 0.5) / N_CLASSES
LOGIT_B = 0.02                        # EUR/GJ logit scale, biofuel choice (smoothing; bias-tested)
SPREAD = 0.10                         # calibrated biofuel-cost spread (2025 price EUR 208)
LOGIT_BANK = 0.05                     # EUR/GJ logit scale, sell-all vs bank (smoothing; bias-tested)


@dataclass
class Equilibrium:
    prices: np.ndarray
    fleet: pd.DataFrame          # year-level fleet outcomes
    by_type: pd.DataFrame        # year x type outcomes
    converged: bool
    iterations: int


def cost_classes(st: ShipType, spread: float, offset: float = 0.5) -> list[tuple[ShipType, float]]:
    """Split a type into N_CLASSES equal-weight biofuel-cost classes at quantiles
    (j + offset) / N_CLASSES. Each type gets its own offset so that the switching prices of all
    types are spread out instead of stacked (which would make fleet supply jump in big steps).
    Each class also gets an intensity g0 from the type's own distribution (classes paired in reverse
    order, a simple Latin-hypercube design), so cleaner ships (e.g. on MGO) can be under the 2%
    borrowing cap as in the data."""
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


def _solve_class(args):
    st, weight, market, rules, seed = args
    dp = ShipDP(st, market, rules, logit_b=LOGIT_B, logit_bank=LOGIT_BANK, **GRID)
    sim = dp.simulate(dp.solve(), n_ships=N_SIM, seed=seed)
    sim["type"] = st.name.rsplit("_c", 1)[0]
    sim["weight"] = weight
    return sim


def run_all(classes, market, rules, workers=None, seed0=0):
    jobs = [(st, w, market, rules, seed0 + i) for i, (st, w) in enumerate(classes)]
    workers = workers or os.cpu_count() or 1
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            sims = list(ex.map(_solve_class, jobs))
    else:
        sims = [_solve_class(j) for j in jobs]
    return pd.concat(sims, ignore_index=True)


def aggregate(sim: pd.DataFrame) -> pd.DataFrame:
    w = sim.weight
    g = sim.assign(S=sim.sold_t * w, D=sim.bought_t * w,
                   **{c + "_w": sim[c] * w for c in ["mean_b", "share_in_pool", "share_pay",
                                                     "share_borrow", "mean_bank_t", "cost_bio", "cost_ets",
                                                     "cost_fee", "cost_pool_net", "cost_intermediation",
                                                     "cost_penalty", "energy_GJ", "bio_abate_t",
                                                     "borrow_t", "cost_bank_credit", "bio_GJ",
                                                     "gap_t", "payer_repeat", "escal_paid"]})
    f = g.groupby("year").agg(supply_t=("S", "sum"), demand_t=("D", "sum"), ships=("weight", "sum"),
                              b=("mean_b_w", "sum"), pool=("share_in_pool_w", "sum"),
                              pay=("share_pay_w", "sum"), borrow=("share_borrow_w", "sum"),
                              bank_t=("mean_bank_t_w", "sum"),
                              **{c: (c + "_w", "sum") for c in ["cost_bio", "cost_ets", "cost_fee", "cost_pool_net",
                                                                 "cost_intermediation", "cost_penalty", "energy_GJ",
                                                                 "bio_abate_t", "borrow_t", "cost_bank_credit",
                                                                 "bio_GJ", "gap_t", "payer_repeat", "escal_paid"]})
    for c in ["b", "pool", "pay", "borrow"]:
        f[c] = f[c] / f.ships
    f.rename(columns={"b": "mean_bio_share", "pool": "share_in_pool", "pay": "share_pay",
                      "borrow": "share_borrow", "bank_t": "fleet_bank_t"}, inplace=True)
    return f


def solve_equilibrium(types=None, spread=SPREAD, market=None, rules=None, p0=None, renew: RenewableMarket = None,
                      m0=None, max_iter=30, tol=0.03, step=0.5, verbose=True, workers=None, checkpoint=None):
    """Prices where pool supply = demand in every year (relative gap < tol) and, with `renew`,
    where renewable demand = supply (|log gap| < tol, or the price sits at the e-fuel ceiling)."""
    types = types or ship_types()
    market = market or Market()
    rules = rules or Rules()
    offsets = (np.arange(len(types)) + 0.5) / len(types)
    classes = [c for st, o in zip(types, offsets) for c in cost_classes(st, spread, o)]
    if market.access_persistent:      # a fixed share of ships never uses pools; the rest always can
        th = market.access_loss
        classes = ([(replace(st, access_override=0.0), w * (1 - th)) for st, w in classes]
                   + [(replace(st, name=st.name + "_na", access_override=1.0), w * th) for st, w in classes])
    p = np.array(p0 if p0 is not None else market.pool_price, float)
    m = np.array(m0 if m0 is not None else market.ren_mult, float)
    if renew is not None and renew.efuel_K is None:
        m = np.minimum(m, renew.cap_mult)
    real = 1.0 if rules.penalty_indexed else (1 + market.inflation) ** -(YEARS[:len(p)] - 2025)
    p_max = float(penalty_per_t(91.5, 0)) * real * 2.0 - market.phi   # escalated buyers pay up to 2x
    if rules.price_linked_penalty is not None:
        p_max = np.full(len(p), 1000.0)                                  # penalty moves with the price
    steps = np.full(len(p), step); bsteps = np.full(len(p), 0.3)
    last_gap = np.zeros(len(p)); last_b = np.zeros(len(p)); bgap = np.zeros(len(p)); hist = []
    for it in range(1, max_iter + 1):
        sim = run_all(classes, replace(market, pool_price=p, ren_mult=m), rules, workers)
        f = aggregate(sim)
        gap = ((f.demand_t - f.supply_t) / (f.demand_t + f.supply_t + 1e-9)).to_numpy()
        if renew is not None:
            q = f.bio_GJ.to_numpy()
            if renew.efuel_K is None:
                at_cap = (m >= renew.cap_mult * 0.999) & (q >= renew.q_bar * renew.cap_mult ** renew.eps)
                bgap = np.where(at_cap, 0.0, np.clip(np.log(np.maximum(q, 1.0) / (renew.q_bar * m ** renew.eps)), -1.5, 1.5))
            else:
                bgap = np.clip(np.log(np.maximum(q, 1.0) / renew.q_supply(m)), -1.5, 1.5)
        if checkpoint is not None:
            pd.DataFrame({"year": YEARS[:len(p)], "price": p, "ren_mult": m, "gap": gap, "ren_gap": bgap}).to_csv(
                checkpoint, index=False)
        if verbose:
            t40 = min(15, len(p) - 1)
            print(f"iter {it:2d}  pool |gap| {np.abs(gap).max():.3f} ({YEARS[np.abs(gap).argmax()]})  "
                  f"renew |gap| {np.abs(bgap).max():.3f}  p25 {p[0]:5.0f} p30 {p[5]:5.0f} p35 {p[10]:5.0f} "
                  f"p40 {p[t40]:5.0f} p45 {p[min(20, len(p)-1)]:5.0f}  m30 {m[5]:.2f} m40 {m[t40]:.2f}", flush=True)
        if np.abs(gap).max() < tol and np.abs(bgap).max() < tol:
            break
        # outcome-based stop (plan change log, 1 Dec 2026): outside the step years 2043-47 every market has
        # cleared, and the 2040-50 abatement gap has moved < 1% over three iterations
        yrs = YEARS[:len(p)]
        hist.append(f.gap_t[(f.index >= 2040) & (f.index <= 2050)].sum())
        outside = (yrs < 2043) | (yrs > 2047)
        if (it >= 12 and len(hist) >= 4 and np.abs(gap[outside]).max() < tol and np.abs(bgap).max() < 0.10
                and max(abs(h / hist[-1] - 1) for h in hist[-4:-1]) < 0.01):
            if verbose:
                print("stop: outcome stable, residual gaps only in step years", flush=True)
            break
        # adaptive steps: halve when the gap changes sign (overshoot)
        flip = np.sign(gap) * np.sign(last_gap) < 0
        steps = np.where(flip, steps / 2, np.minimum(steps * 1.2, step))
        bflip = np.sign(bgap) * np.sign(last_b) < 0
        bsteps = np.where(bflip, bsteps / 2, np.minimum(bsteps * 1.2, 0.5))
        last_gap, last_b = gap, bgap
        if renew is not None:
            # move the renewable price, and carry the pool price with the marginal renewable cost
            # (p ~ (m C_BIO - s) / R_BIO); then correct the pool margin by its own gap
            m_new = m * np.exp(bsteps * bgap)
            m_new = np.minimum(m_new, renew.cap_mult) if renew.efuel_K is None else np.minimum(m_new, 20.0)
            s_ets = market.ets_price * market.ets_share * TTW_CO2_FOSSIL / 1e3
            ratio = np.maximum(m_new * C_BIO - s_ets, 1.0) / np.maximum(m * C_BIO - s_ets, 1.0)
            p, m = p * ratio, m_new
        p = np.clip(p * np.exp(steps * gap), 1.0, p_max)
        if steps.max() < 0.005 and (renew is None or bsteps.max() < 0.005):
            break                          # prices pinned down; remaining gap is supply lumpiness
    ok = bool(np.abs(gap).max() < tol and np.abs(bgap).max() < tol)
    eq = Equilibrium(p, f.assign(price=p, gap=gap, ren_mult=m, ren_gap=bgap), sim, ok, it)
    eq.ren_mult = m
    return eq


TARGETS_2025 = {"price": 208.0, "share_pay": 0.035, "share_borrow": 0.02, "share_in_pool": 0.92}


def calibrate(spread_bounds=(0.02, 0.4), fee_bounds=(0.0, 6000.0), rounds=1, steps=4, **kw):
    """Calibrate the biofuel-cost spread s (to the 2025 price) and the pool fee F (to the 2025
    share of ships in pools) by alternating bisections, warm-started from the last price path.
    A smaller s means fewer cheap-biofuel ships and a higher price; a larger F makes more ships
    comply on their own (blend just enough) instead of pooling.
    Note: F cannot produce penalty payers - biofuel (~EUR 260/t) is always cheaper than the
    penalty (~EUR 640/t) - so the observed ~3.5% paying penalties is not a target (see spec 14)."""
    market = kw.pop("market", None) or Market()
    s_lo, s_hi = spread_bounds
    f_lo, f_hi = fee_bounds
    spread, fee, p0, eq = 0.5 * (s_lo + s_hi), market.pool_fee, None, None
    log = []
    for r in range(rounds):
        lo, hi = s_lo, s_hi
        for _ in range(steps):
            spread = 0.5 * (lo + hi)
            eq = solve_equilibrium(spread=spread, market=replace(market, pool_fee=fee), p0=p0,
                                   verbose=False, max_iter=15, **kw)
            p0 = eq.prices
            f25 = eq.fleet.iloc[0]
            log.append(dict(round=r, spread=spread, fee=fee, price=f25.price, pay=f25.share_pay,
                            borrow=f25.share_borrow, pool=f25.share_in_pool, iters=eq.iterations))
            print(log[-1], flush=True)
            lo, hi = (spread, hi) if f25.price > TARGETS_2025["price"] else (lo, spread)
        lo, hi = f_lo, f_hi
        for _ in range(steps):
            fee = 0.5 * (lo + hi)
            eq = solve_equilibrium(spread=spread, market=replace(market, pool_fee=fee), p0=p0,
                                   verbose=False, max_iter=15, **kw)
            p0 = eq.prices
            f25 = eq.fleet.iloc[0]
            log.append(dict(round=r, spread=spread, fee=fee, price=f25.price, pay=f25.share_pay,
                            borrow=f25.share_borrow, pool=f25.share_in_pool, iters=eq.iterations))
            print(log[-1], flush=True)
            lo, hi = (lo, fee) if f25.share_in_pool < TARGETS_2025["share_in_pool"] else (fee, hi)
    return spread, fee, eq, pd.DataFrame(log)


def fit_table(eq: Equilibrium) -> pd.DataFrame:
    f = eq.fleet.iloc[0]
    return pd.DataFrame({"model_2025": [f.price, f.share_in_pool, f.share_borrow, f.share_pay],
                         "observed_2025": [TARGETS_2025[k] for k in ["price", "share_in_pool",
                                                                     "share_borrow", "share_pay"]],
                         "role": ["fitted (spread)", "fitted (pool fee)", "check", "not reproducible"]},
                        index=["price_EUR_t", "share_in_pool", "share_borrow", "share_pay"])


def main():
    import sys
    from .params import PROC
    if "--calibrate" in sys.argv:
        spread, fee, eq, log = calibrate()
        log.to_csv(PROC / "calibration_log.csv", index=False)
        print(f"\nCalibrated spread s = {spread:.3f}, pool fee F = EUR {fee:,.0f}")
        print(fit_table(eq).round(3).to_string())
    else:
        spread, eq = SPREAD, solve_equilibrium()
        print(fit_table(eq).round(3).to_string())
    f = eq.fleet
    f.assign(spread=spread).to_csv(PROC / "equilibrium_fleet.csv")
    print(f"\nEquilibrium (spread {spread:.3f}, FuelEU rules, converged={eq.converged}):")
    print(f[["price", "gap", "supply_t", "demand_t", "mean_bio_share", "share_in_pool", "share_pay",
             "share_borrow", "fleet_bank_t"]].round(3).to_string())
    sim = eq.by_type[eq.by_type.year == 2025]
    lng = sim[sim.type.str.startswith("lng")]
    print("\nLNG share of 2025 pool supply: {:.0%} (observed: about one third)".format(
        (lng.sold_t * lng.weight).sum() / (sim.sold_t * sim.weight).sum()))


if __name__ == "__main__":
    main()
