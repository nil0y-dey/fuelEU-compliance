"""Monte Carlo variation of the headline outcomes at the equilibrium prices (validation V4).

For each experiment, the fleet is simulated again at its equilibrium price paths with 10 seeds, and
the spread of the 2040-2050 abatement gap and of the 2045 penalty-paying share is reported.
Writes results/mc_check.csv.

Usage, from the repository root, after the experiments:
    python -m src.experiments.mc_check base_central cumulative_central
"""
from dataclasses import replace
import sys

import numpy as np
import pandas as pd

import src.model.market as M
from src.experiments.run_2050 import EXPERIMENTS, OUT, build

SEEDS = 10


def check(name):
    exp = EXPERIMENTS[name]
    _, mk = build(exp)
    f = pd.read_csv(OUT / f"fleet_{name}.csv").set_index("year")
    mk = replace(mk, pool_price=f.price.to_numpy(), ren_mult=f.ren_mult.to_numpy())
    classes = M.fleet_classes(mk)
    y = f.index.to_numpy()
    post = (y >= 2040) & (y <= 2050)
    clear = post & ((y < 2043) | (y > 2047))
    rows = []
    for k in range(SEEDS):
        g = M.aggregate(M.run_all(classes, mk, exp.rules, seed0=1000 * (k + 1)))
        rows.append({"experiment": name, "seed": k + 1, "gap_Mt_2040_50": g.gap_t[post].sum() / 1e6,
                     "gap_Mt_excl_2043_47": g.gap_t[clear].sum() / 1e6, "share_pay_2045": g.share_pay.loc[2045]})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main(names):
    path = OUT / "mc_check.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    new = pd.concat([check(n) for n in names], ignore_index=True)
    d = pd.concat([old[~old.experiment.isin(names)] if len(old) else old, new], ignore_index=True)
    d.to_csv(path, index=False)
    s = d.groupby("experiment").agg(["mean", "std", "min", "max"]).drop(columns="seed")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
