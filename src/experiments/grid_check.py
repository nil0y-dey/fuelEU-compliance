"""Numerical check of the grid of renewable shares.

The main runs choose a ship's biofuel-equivalent share from B_GRID (src/model/params.py), whose top
points are 0.80, 1.00 and 1.17. With the conversion cap (0.898 in 2045, 0.952 in 2046), the largest
share available in 2045 and 2046 is therefore 0.80, just below the 0.815 that a ship on fuel oil needs
to meet the 2045 limit on its own. This script repeats experiments with three more points (0.85, 0.90,
0.95), so that the cap, not the grid, limits the share.

Writes results/fleet_grid15_<name>.csv and results/summary_grid15_<name>.csv. Interrupted runs resume
from results/.checkpoints/grid15_<name>.csv.
Usage, from the repository root:
    python -m src.experiments.grid_check base_central cumulative_central indexed_central
"""
import sys

import numpy as np
import pandas as pd

import src.model.params as P
import src.model.ship_dp as SD

FINE = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.85, 0.90, 0.95, 1.0, 1.17])
P.B_GRID = FINE
SD.B_GRID = FINE    # ship_dp imported the grid by name; worker processes inherit both at fork

import src.experiments.run_2050 as R   # noqa: E402  (after the grid is replaced)


def run(name):
    out = f"grid15_{name}"
    if (R.OUT / f"summary_{out}.csv").exists():
        print(f"{out}: already done", flush=True)
        return
    exp = R.EXPERIMENTS[name]
    renew, mk = R.build(exp)
    p0, m0, step = R.start_values(out, renew)
    R.CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    print(f"{out}: code {R.code_fingerprint()} with B_GRID {FINE.tolist()}", flush=True)
    eq = R.M.solve_equilibrium(market=mk, rules=exp.rules, p0=p0, m0=m0, renew=renew, max_iter=30, step=step,
                               checkpoint=R.CHECKPOINTS / f"{out}.csv")
    fleet = eq.fleet.copy()
    fleet.index.name = "year"
    fleet.to_csv(R.OUT / f"fleet_{out}.csv")
    row = R.summarise(out, eq, exp, mk.beta)
    row["code_version"] = f"{row['code_version']}+grid15"
    pd.DataFrame([row]).to_csv(R.OUT / f"summary_{out}.csv", index=False)
    print(pd.Series(row).to_string(), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
