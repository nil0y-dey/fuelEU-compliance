"""Does a common biofuel-price shock make banking valuable? (spec section 16)

Run from the repository root (after src/model/market.py has been run once, or it solves the
deterministic equilibrium itself, ~5 min):
    python -m src.experiments.bio_shock_test
For each shock size sigma, solves every ship class under FuelEU (R5) and under flexible rules
(R0: surplus transferable, not lost on exit), simulates the fleet along common shock paths, and
reports fleet banking and expected private compliance cost. Writes results/bio_shock_summary.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import numpy as np
import pandas as pd

from src.model.params import Market, R0_FREE, R5_FUELEU, ship_types, PROC
from src.model.market import cost_classes, solve_equilibrium, SPREAD, GRID, LOGIT_B, LOGIT_BANK
from src.model.bio_shock import BioShock, ShockedShipDP

OUT = Path(__file__).resolve().parents[2] / "results"
N_PATHS, N_SHIPS = 12, 150
SIGMAS = [0.0, 0.15, 0.30, 0.45]


def deterministic_prices():
    f = PROC / "equilibrium_fleet.csv"
    if f.exists():
        d = pd.read_csv(f)
        if "spread" in d and abs(d.spread.iloc[0] - SPREAD) < 1e-9:
            return d.price.to_numpy()
    eq = solve_equilibrium()
    eq.fleet.assign(spread=SPREAD).to_csv(f)
    return eq.prices


def _job(args):
    st, w, rules, shock, price_z, seed = args
    dp = ShockedShipDP(st, Market(), rules, shock, price_z, logit_b=LOGIT_B, logit_bank=LOGIT_BANK, **GRID)
    sol = dp.solve()
    rng = np.random.default_rng(seed)
    out = []
    for k in range(N_PATHS):
        dp.z_path = shock.path(dp.T, np.random.default_rng(1000 + k))    # common path across ships
        s = dp.simulate(sol, n_ships=N_SHIPS, seed=int(rng.integers(1e9)))
        s["path"], s["weight"] = k, w
        out.append(s)
    return pd.concat(out)


def run(rules, shock, price_z, classes):
    jobs = [(st, w, rules, shock, price_z, i) for i, (st, w) in enumerate(classes)]
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        sims = list(ex.map(_job, jobs))
    sim = pd.concat(sims)
    cols = ["cost_bio", "cost_ets", "cost_fee", "cost_pool_net", "cost_penalty", "cost_bank_credit", "mean_bank_t",
            "share_borrow", "sold_t", "bought_t"]
    fleet = (sim[cols].mul(sim.weight, axis=0).assign(year=sim.year, path=sim.path)
             .groupby(["path", "year"]).sum())
    return fleet


def main():
    OUT.mkdir(exist_ok=True)
    mk = Market()
    p_eq = deterministic_prices()
    types = ship_types()
    off = (np.arange(len(types)) + 0.5) / len(types)
    classes = [c for st, o in zip(types, off) for c in cost_classes(st, SPREAD, o)]
    disc = mk.beta ** np.arange(len(p_eq))
    rows = []
    for sigma in SIGMAS:
        shock = BioShock(sigma=max(sigma, 1e-6))
        price_z = shock.price_paths(p_eq, mk)
        for name, rules in [("R5", R5_FUELEU), ("R0", R0_FREE)]:
            f = run(rules, shock, price_z, classes)
            cost = f[["cost_bio", "cost_ets", "cost_fee", "cost_pool_net", "cost_penalty",
                      "cost_bank_credit"]].sum(axis=1)
            pv = cost.groupby("path").apply(lambda c: (c.to_numpy() * disc).sum() / 1e9)
            rows.append({"sigma": sigma, "rules": name,
                         "pv_private_cost_bnEUR": pv.mean(), "sd_pv_cost_bnEUR": pv.std(),
                         "mean_fleet_bank_Mt": f.mean_bank_t.mean() / 1e6,
                         "max_fleet_bank_Mt": f.mean_bank_t.max() / 1e6,
                         "price_low_mid_high_2030": np.round(price_z[5], 0).tolist()})
            print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
            pd.DataFrame(rows).to_csv(OUT / "bio_shock_summary.csv", index=False)


if __name__ == "__main__":
    main()
