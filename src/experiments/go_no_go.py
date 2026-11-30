"""Go/no-go check (proposal v2, week 6): does the single-ship policy show non-trivial structure?

Run from the repository root:  python -m src.experiments.go_no_go
Uses an assumed pool price path that steps up with the 2030 and 2035 limits (EUR 208 / 330 / 480);
the market module will replace it with an equilibrium path.
"""
from dataclasses import replace
import numpy as np
from src.model.params import ship_types, Market, YEARS
from src.model.ship_dp import ShipDP

STEP = np.where(YEARS < 2030, 208.0, np.where(YEARS < 2035, 330.0, 480.0))
COLS = ["mean_b", "share_bank_or_sell", "share_buy", "share_borrow", "mean_bank_t"]


def run(st, price, hazard=0.25, sigma_scale=1.0, c_bio=None):
    st = replace(st, exit_hazard=hazard) if c_bio is None else replace(st, c_bio=c_bio, exit_hazard=hazard)
    dp = ShipDP(st, Market(pool_price=price, exit_hazard=hazard))
    sim = dp.simulate(dp.solve(), n_ships=3000, sigma_scale=sigma_scale)
    return sim.set_index("year")


def main():
    types = {t.name: t for t in ship_types()}
    lng = types["lng_high_large"]
    show = [2025, 2027, 2029, 2030, 2034, 2035]
    print("1. Flat price EUR 208 (container_large): trivial benchmark")
    print(run(types["container_large"], np.full(len(YEARS), 208.0))[COLS].loc[show].round(3), "\n")
    print("2. High-slip LNG, stepped price, FuelEU rules (exit hazard 0.25)")
    print(run(lng, STEP)[COLS].loc[show].round(3), "\n")
    print("3. Same without exit risk (hazard 0)")
    print(run(lng, STEP, hazard=0.0)[COLS].loc[show].round(3), "\n")
    for s in (0.5, 1.0):
        print(f"4. No exit risk, shocks x{s}: bank held in 2029 = "
              f"{run(lng, STEP, hazard=0.0, sigma_scale=s).mean_bank_t[2029]:,.0f} t")
    print("\n5. Container_large, stepped price, biofuel premium EUR 18/GJ")
    print(run(types["container_large"], STEP, c_bio=18.0)[COLS].loc[[2025, 2029, 2030, 2034, 2035, 2039]].round(3))


if __name__ == "__main__":
    main()
