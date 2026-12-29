"""Two checks of the base case at its equilibrium prices.

1. Calibration: the 2025 outcomes when one calibrated value is changed at a time, and once with a pool price
   that is 5% higher in 2025, which shows how strongly the pool market responds to the price.
   Writes results/check_calibration.csv.
2. Random draws: the abatement gap of the fleet simulated with ten other seeds.
   Writes results/check_seeds.csv.

Usage, from the repository root, after `run_scenarios base`:
    python -m src.experiments.check_calibration
"""
import numpy as np
import pandas as pd

from src.experiments.check_results import simulate_at_stored_prices
from src.experiments.run_scenarios import OUT


def calibration():
    price = pd.read_csv(OUT / "fleet_base.csv").price.to_numpy()
    higher = np.where(np.arange(len(price)) == 0, 1.05 * price, price)
    cases = {"base case": {}, "pool price 2025 +5%": {"pool_price": higher},
             "cost spread 0.08": {"spread": 0.08}, "cost spread 0.12": {"spread": 0.12},
             "pool fee 50": {"pool_fee": 50.0}, "pool fee 200": {"pool_fee": 200.0},
             "no pool access 5%": {"access_loss": 0.05}, "no pool access 10%": {"access_loss": 0.10}}
    rows = []
    for label, change in cases.items():
        f = simulate_at_stored_prices("base", **change)[0].loc[2025]
        rows.append({"case": label, "share_in_pool": f.share_in_pool, "share_pay": f.share_pay,
                     "share_borrow": f.share_borrow,
                     "pool_imbalance": (f.demand_t - f.supply_t) / (f.demand_t + f.supply_t)})
    d = pd.DataFrame(rows).set_index("case")
    base = d.pool_imbalance["base case"]
    slope = (d.pool_imbalance["pool price 2025 +5%"] - base) / np.log(1.05)
    d["price_change_to_clear_pct"] = 100 * (np.exp(-(d.pool_imbalance - base) / slope) - 1)
    d.loc["pool price 2025 +5%", "price_change_to_clear_pct"] = np.nan
    return d


def seeds(n=10):
    gap = [simulate_at_stored_prices("base", seed0=1000 * k)[0].gap_t.loc[2040:2050].sum() / 1e6
           for k in range(1, n + 1)]
    return pd.DataFrame({"seed": range(1, n + 1), "gap_Mt_2040_50": gap})


if __name__ == "__main__":
    c, s = calibration(), seeds()
    c.to_csv(OUT / "check_calibration.csv")
    s.to_csv(OUT / "check_seeds.csv", index=False)
    print(c.round(4).to_string(), "\n")
    print(s.gap_Mt_2040_50.agg(["mean", "min", "max"]).round(2).to_string())
