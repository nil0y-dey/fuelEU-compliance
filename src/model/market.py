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

from .params import YEARS, C_BIO, Market, Rules, ShipType, ship_types, penalty_per_t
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


def run_all(classes, market, rules, workers=None):
    jobs = [(st, w, market, rules, i) for i, (st, w) in enumerate(classes)]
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
                                                     "borrow_t", "cost_bank_credit"]})
    f = g.groupby("year").agg(supply_t=("S", "sum"), demand_t=("D", "sum"), ships=("weight", "sum"),
                              b=("mean_b_w", "sum"), pool=("share_in_pool_w", "sum"),
                              pay=("share_pay_w", "sum"), borrow=("share_borrow_w", "sum"),
                              bank_t=("mean_bank_t_w", "sum"),
                              **{c: (c + "_w", "sum") for c in ["cost_bio", "cost_ets", "cost_fee", "cost_pool_net",
                                                                 "cost_intermediation", "cost_penalty", "energy_GJ",
                                                                 "bio_abate_t", "borrow_t", "cost_bank_credit"]})
    for c in ["b", "pool", "pay", "borrow"]:
        f[c] = f[c] / f.ships
    f.rename(columns={"b": "mean_bio_share", "pool": "share_in_pool", "pay": "share_pay",
                      "borrow": "share_borrow", "bank_t": "fleet_bank_t"}, inplace=True)
    return f


def solve_equilibrium(types=None, spread=SPREAD, market=None, rules=None, p0=None,
                      max_iter=30, tol=0.03, step=0.5, damp=None, verbose=True, workers=None):
    """Find the price path where pool supply = demand in every year (relative gap < tol)."""
    types = types or ship_types()
    market = market or Market()
    rules = rules or Rules()
    offsets = (np.arange(len(types)) + 0.5) / len(types)
    classes = [c for st, o in zip(types, offsets) for c in cost_classes(st, spread, o)]
    p = np.array(p0 if p0 is not None else market.pool_price, float)
    p_max = float(penalty_per_t(91.5, 0)) - market.phi          # buyers never pay more than the penalty
    if rules.price_linked_penalty is not None:
        p_max = 1000.0                                           # penalty moves with the price
    steps = np.full(len(p), step)
    last_gap = np.zeros(len(p))
    for it in range(1, max_iter + 1):
        sim = run_all(classes, replace(market, pool_price=p), rules, workers)
        f = aggregate(sim)
        gap = ((f.demand_t - f.supply_t) / (f.demand_t + f.supply_t + 1e-9)).to_numpy()
        if verbose:
            print(f"iter {it:2d}  max|gap| {np.abs(gap).max():.3f}  "
                  f"p2025 {p[0]:6.1f}  p2030 {p[5]:6.1f}  p2035 {p[10]:6.1f}", flush=True)
        if np.abs(gap).max() < tol:
            return Equilibrium(p, f.assign(price=p, gap=gap), sim, True, it)
        # adaptive step per year: halve it when the gap changes sign (price overshot)
        flip = np.sign(gap) * np.sign(last_gap) < 0
        steps = np.where(flip, steps / 2, np.minimum(steps * 1.2, step))
        last_gap = gap
        p = np.clip(p * np.exp(steps * gap), 1.0, p_max)
        if steps.max() < 0.005:            # prices pinned down; remaining gap is supply lumpiness
            break
    return Equilibrium(p, f.assign(price=p, gap=gap), sim, np.abs(gap).max() < tol, it)
    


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
