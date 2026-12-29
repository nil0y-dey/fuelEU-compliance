"""Check that the code reproduces the stored results.

For each scenario, the fleet is simulated once at the equilibrium prices in results/fleet_<name>.csv and
compared with the outcomes stored there. This takes about 15 seconds per scenario, against several minutes
for solving the equilibrium again.

Usage, from the repository root:
    python -m src.experiments.check_results            # all scenarios
    python -m src.experiments.check_results base indexed
"""
from dataclasses import replace
import sys

import numpy as np
import pandas as pd

import src.model.market as M
from src.model.params import YEARS
from src.experiments.run_scenarios import OUT, SCENARIOS, build, in_horizon


def simulate_at_stored_prices(name, seed0=0, spread=None, **changes):
    """Fleet outcomes at the stored equilibrium prices, with optional changes to the market settings."""
    sc = SCENARIOS[name]
    stored = pd.read_csv(OUT / f"fleet_{name}.csv").set_index("year")
    _, market = build(sc)
    market = replace(market, pool_price=stored.price.to_numpy(), ren_mult=stored.ren_mult.to_numpy())
    market = replace(market, **changes)
    spread = sc.cost_spread if spread is None else spread
    return M.aggregate(M.run_all(M.fleet_classes(market, spread, M.fleet_types(sc.lng_factor)), market, sc.rules, seed0=seed0)), stored


def largest_difference(name):
    """Largest difference between simulated and stored outcomes, relative to each outcome's maximum."""
    new, stored = simulate_at_stored_prices(name)
    return max(float((new[c] - stored[c]).abs().max() / max(stored[c].abs().max(), 1e-12)) for c in new.columns)


if __name__ == "__main__":
    for n in sys.argv[1:] or SCENARIOS:
        if SCENARIOS[n].horizon_end == YEARS[-1]:
            d = largest_difference(n)
            print(f"{n:32s} largest relative difference {d:.1e}  {'ok' if d < 1e-8 else 'DIFFERENT'}", flush=True)
        else:
            in_horizon(n, "src.experiments.check_results")
