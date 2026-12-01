"""Pool and biofuel market equilibrium with a common biofuel-price shock (spec sections 17-18).

Prices now depend on the year and the shock state: p_t(z), z in {low, mid, high} biofuel cost.
Ships know the price function and the shock's Markov chain. The fleet's bank depends on the past
shock path, so we use approximate aggregation: simulate the whole fleet along K common shock paths,
pool all path-years in which state z occurs in year t, and set p_t(z) so that pool supply equals
demand in each (t, z) cell. Price adjustment as in market.py (adaptive step per cell).

Biofuel supply curve: the biofuel premium a ship pays is c_i * m_z * mu_t(z), with
mu_t(z) = (Q_t(z) / Q_ref_t)^(1/eps), where Q_t(z) is the biofuel supplied in that cell and
Q_ref_t the fleet's use in the deterministic calibrated equilibrium (so the deterministic model and
its calibration are unchanged). eps is the short-run supply elasticity (base 2; test 1 and 4).
mu is a second price, found jointly with the pool price by tatonnement on biofuel excess demand
log(Q_demand / Q_supply(mu)). (Iterating mu = (Q_demand/Q_ref)^(1/eps) directly is a cobweb and
diverges, because the fleet's biofuel demand is far more elastic than supply.)

Starting point: the partial-equilibrium price function of bio_shock.py, mu = 1.

Run from the repository root:
    python -m src.model.shock_market 0.45 2     # sigma 0.45, eps 2: FuelEU and flexible rules
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os
import sys
import numpy as np
import pandas as pd

from .params import Market, Rules, R0_FREE, R5_FUELEU, ship_types, PROC, penalty_per_t
from .market import cost_classes, SPREAD, GRID, LOGIT_B, LOGIT_BANK, solve_equilibrium
from .bio_shock import BioShock, ShockedShipDP

K_PATHS, N_SHIPS = 24, 50
MIN_CELL = 3                      # cells with fewer path-years are reported, not required to clear


@dataclass
class ShockEquilibrium:
    price_z: np.ndarray           # (T, 3)
    cells: pd.DataFrame           # (year, z) supply, demand, gap, n path-years
    paths: pd.DataFrame           # (path, year) fleet outcomes
    converged: bool
    iterations: int


def _job(args):
    st, w, rules, shock, price_z, mu, seed, paths = args
    dp = ShockedShipDP(st, Market(), rules, shock, price_z, logit_b=LOGIT_B, logit_bank=LOGIT_BANK, **GRID)
    dp.mu = mu
    sol = dp.solve()
    out = []
    for k, zp in enumerate(paths):
        dp.z_path = zp
        s = dp.simulate(sol, n_ships=N_SHIPS, seed=seed * 1000 + k)
        s["path"], s["weight"] = k, w
        out.append(s)
    return pd.concat(out)


def simulate_fleet(classes, rules, shock, price_z, mu, paths, workers=None):
    jobs = [(st, w, rules, shock, price_z, mu, i, paths) for i, (st, w) in enumerate(classes)]
    with ProcessPoolExecutor(workers or os.cpu_count() or 1) as ex:
        sim = pd.concat(list(ex.map(_job, jobs)))
    cols = ["sold_t", "bought_t", "cost_bio", "cost_ets", "cost_fee", "cost_pool_net", "cost_intermediation",
            "cost_penalty", "cost_bank_credit", "mean_bank_t", "borrow_t", "bio_abate_t", "bio_GJ"]
    shares = ["share_in_pool", "share_borrow", "share_pay"]
    g = sim[cols + shares].mul(sim.weight, axis=0)
    g[["year", "path"]] = sim[["year", "path"]]
    f = g.groupby(["path", "year"]).sum()
    ships = sim.groupby(["path", "year"]).weight.sum()
    f[shares] = f[shares].div(ships, axis=0)
    return f


def solve_shock_equilibrium(shock: BioShock, rules: Rules, p_eq, q_ref, eps=2.0, types=None, max_iter=20,
                            tol=0.05, step=0.5, seed=7, verbose=True):
    """Joint pool-price and biofuel-multiplier equilibrium by (year, state) cell."""
    types = types or ship_types()
    mk = Market()
    off = (np.arange(len(types)) + 0.5) / len(types)
    classes = [c for st, o in zip(types, off) for c in cost_classes(st, SPREAD, o)]
    T = len(p_eq)
    rng = np.random.default_rng(seed)
    paths = [shock.path(T, rng) for _ in range(K_PATHS)]
    Z = np.array(paths)                                     # (K, T)
    price = shock.price_paths(p_eq, mk)                     # start: partial equilibrium
    mu = np.ones_like(price)
    p_max = float(penalty_per_t(91.5, 0)) - mk.phi
    steps = np.full(price.shape, step)
    bsteps = np.full(price.shape, 0.3)
    last = np.zeros(price.shape)
    blast = np.zeros(price.shape)
    qr = q_ref[:, None]
    for it in range(1, max_iter + 1):
        f = simulate_fleet(classes, rules, shock, price, mu, paths)
        S = f.sold_t.unstack().to_numpy()                   # (K, T)
        D = f.bought_t.unstack().to_numpy()
        Q = f.bio_GJ.unstack().to_numpy()
        vol = np.mean(S + D)                                # typical market volume per path-year
        n = np.zeros(price.shape); q = np.zeros(price.shape)
        Sc = np.zeros(price.shape); Dc = np.zeros(price.shape)
        for z in range(3):
            m = Z == z
            n[:, z] = m.sum(0)
            k = np.maximum(n[:, z], 1)
            Sc[:, z] = np.where(m, S, 0).sum(0) / k
            Dc[:, z] = np.where(m, D, 0).sum(0) / k
            q[:, z] = np.where(m, Q, 0).sum(0) / k
        # pool: relative gap; thin markets (little trade either way) count as cleared
        gap = np.where(n > 0, (Dc - Sc) / np.maximum(Dc + Sc, 0.05 * vol), 0.0)
        # biofuel: log excess demand at the current multiplier
        bgap = np.where(n > 0, np.clip(np.log(np.maximum(q, 1e-3 * qr) / (qr * mu ** eps)), -1.5, 1.5), 0.0)
        ok_cells = n >= MIN_CELL
        pg, bg = np.abs(gap[ok_cells]).max(), np.abs(bgap[ok_cells]).max()
        if verbose:
            t, z = np.unravel_index(np.abs(np.where(ok_cells, gap, 0)).argmax(), gap.shape)
            tb, zb = np.unravel_index(np.abs(np.where(ok_cells, bgap, 0)).argmax(), gap.shape)
            print(f"iter {it:2d}  pool |gap| {pg:.3f} ({2025 + t},z{z})  bio |gap| {bg:.3f} ({2025 + tb},z{zb})  "
                  f"thin max {np.abs(gap[~ok_cells]).max() if (~ok_cells).any() else 0:.2f}  "
                  f"mu {mu.min():.2f}-{mu.max():.2f}  p2030 {price[5].round(0)}  mu2030 {mu[5].round(2)}  "
                  f"p2035 {price[10].round(0)}", flush=True)
        if pg < tol and bg < tol:
            break
        flip = np.sign(gap) * np.sign(last) < 0
        steps = np.where(flip, steps / 2, np.minimum(steps * 1.2, step))
        bflip = np.sign(bgap) * np.sign(blast) < 0
        bsteps = np.where(bflip, bsteps / 2, np.minimum(bsteps * 1.2, 0.5))
        last, blast = gap, bgap
        price = np.clip(price * np.exp(steps * gap), 1.0, p_max)
        mu = np.clip(mu * np.exp(bsteps * bgap), 0.2, 5.0)
    cells = pd.DataFrame([{"year": 2025 + t, "z": z, "price": price[t, z], "bio_multiplier": mu[t, z],
                           "gap": gap[t, z], "bio_gap": bgap[t, z], "bio_GJ": q[t, z],
                           "n_path_years": n[t, z]} for t in range(T) for z in range(3)])
    ok = bool(pg < tol and bg < tol)
    eq = ShockEquilibrium(price, cells, f, ok, it)
    eq.mu = mu
    return eq


def reference_path():
    """Deterministic calibrated equilibrium: pool prices and fleet biofuel use per year (cached)."""
    f = PROC / "equilibrium_fleet.csv"
    if f.exists():
        d = pd.read_csv(f)
        if "bio_GJ" in d and "spread" in d and abs(d.spread.iloc[0] - SPREAD) < 1e-9:
            return d.price.to_numpy(), d.bio_GJ.to_numpy()
    p0 = pd.read_csv(f).price.to_numpy() if f.exists() else None
    eq = solve_equilibrium(p0=p0)
    eq.fleet.assign(spread=SPREAD).to_csv(f)
    return eq.prices, eq.fleet.bio_GJ.to_numpy()


def summarise(eq: ShockEquilibrium, name, sigma, beta):
    f = eq.paths
    disc = beta ** np.arange(f.index.get_level_values("year").nunique())
    real = f[["cost_bio", "cost_fee", "cost_intermediation", "cost_bank_credit"]].sum(axis=1)
    pv = real.groupby("path").apply(lambda c: (c.to_numpy() * disc).sum() / 1e9)
    return {"sigma": sigma, "rules": name, "converged": eq.converged, "iterations": eq.iterations,
            "max_gap": float(eq.cells.gap.abs().max()),
            "pv_real_cost_bnEUR": pv.mean(), "sd_pv_real_cost_bnEUR": pv.std(),
            "mean_fleet_bank_Mt": f.mean_bank_t.mean() / 1e6,
            "p95_fleet_bank_Mt": f.mean_bank_t.quantile(0.95) / 1e6,
            "mean_share_borrow": f.share_borrow.mean(),
            "bio_multiplier_2030_low_mid_high": eq.cells.query("year == 2030").bio_multiplier.round(2).tolist(),
            "price_2030_low_mid_high": eq.price_z[5].round(0).tolist(),
            "price_2035_low_mid_high": eq.price_z[10].round(0).tolist()}


def main(sigma=0.45, eps=2.0, rule_sets=("R5", "R0")):
    out = PROC.parent.parent / "results"
    out.mkdir(exist_ok=True)
    p_eq, q_ref = reference_path()
    shock = BioShock(sigma=sigma)
    rules_map = {"R5": R5_FUELEU, "R0": R0_FREE}
    summ = out / "shock_ge_summary.csv"
    rows = pd.read_csv(summ).to_dict("records") if summ.exists() else []
    for name in rule_sets:
        print(f"\n=== sigma {sigma}, eps {eps}, {name} ===", flush=True)
        eq = solve_shock_equilibrium(shock, rules_map[name], p_eq, q_ref, eps=eps)
        eq.cells.assign(sigma=sigma, eps=eps, rules=name).to_csv(
            out / f"shock_ge_cells_s{sigma}_e{eps}_{name}.csv", index=False)
        r = summarise(eq, name, sigma, Market().beta)
        r["eps"] = eps
        rows = [x for x in rows if not (x["sigma"] == sigma and x.get("eps") == eps and x["rules"] == name)] + [r]
        pd.DataFrame(rows).to_csv(summ, index=False)
        print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    a = [float(x) for x in sys.argv[1:3]]
    main(*(a or [0.45, 2.0]))
