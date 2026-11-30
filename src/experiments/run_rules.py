"""Rule experiments (docs/model_spec.md, section 10): solve the market equilibrium under each rule
set and compare prices, compliance cost, biofuel use, banking and borrowing.

Run from the repository root:
    python -m src.experiments.run_rules                 # all experiments (about 1-1.5 h on 2 cores)
    python -m src.experiments.run_rules R0 R5 P2        # only these
Writes results/experiments_fleet.csv (year-level) and results/experiments_summary.csv.

Experiments
  R0  flexible: surplus not lost on exit; borrow up to 2% of limit x energy, partial allowed,
      repay 1.0, consecutive borrowing allowed; no escalation
  R1  R0 + surplus bound to the ship (lost if it leaves EU trade)
  R2  R1 + borrowing all-or-nothing (only if the whole deficit is within the 2% cap)
  R3  R2 + 1.1 repayment, no consecutive borrowing
  R5  R3 + penalty escalation = FuelEU (calibrated baseline)
  P2, P3       FuelEU with penalty = 2x / 3x the year's pool price (CCTS-, Korea-style)
  R5_scarce, P2_scarce   same with biofuel 50% dearer (does the penalty start to bind?)
  NoPool_R5, NoPool_R0   no pooling at all (each ship complies alone); no market to solve
"""
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd

from src.model.params import (Market, Rules, R0_FREE, R1_SHIPBOUND, R2_CAP, R3_REPAY, R5_FUELEU,
                              ship_types, YEARS)
from src.model.market import solve_equilibrium

OUT = Path(__file__).resolve().parents[2] / "results"
COST = ["cost_bio", "cost_fee", "cost_intermediation", "cost_penalty", "cost_ets"]


def experiments():
    base = ship_types()
    dear = [replace(t, c_bio=t.c_bio * 1.5) for t in base]
    return {
        "R0": (base, R0_FREE), "R1": (base, R1_SHIPBOUND), "R2": (base, R2_CAP),
        "R3": (base, R3_REPAY), "R5": (base, R5_FUELEU),
        "P2": (base, replace(R5_FUELEU, price_linked_penalty=2.0, escalation=False)),
        "P3": (base, replace(R5_FUELEU, price_linked_penalty=3.0, escalation=False)),
        "R5_scarce": (dear, R5_FUELEU),
        "P2_scarce": (dear, replace(R5_FUELEU, price_linked_penalty=2.0, escalation=False)),
    }


def summarise(name, f, beta):
    disc = beta ** np.arange(len(f))
    # real costs, excl. transfers; banked surplus leaving the model (end of horizon, transferable
    # bank of exiting ships) is credited at the pool price, its value for future compliance
    resource = f[["cost_bio", "cost_fee", "cost_intermediation", "cost_bank_credit"]].sum(axis=1)
    return {
        "experiment": name,
        "price_2025": f.price.iloc[0], "price_2030": f.price.iloc[5], "price_2035": f.price.iloc[10],
        "pv_resource_cost_bnEUR": (resource * disc).sum() / 1e9,
        "pv_penalties_bnEUR": (f.cost_penalty * disc).sum() / 1e9,
        "pv_ets_bnEUR": (f.cost_ets * disc).sum() / 1e9,
        "bio_abatement_Mt_total": f.bio_abate_t.sum() / 1e6,
        "max_fleet_bank_Mt": f.fleet_bank_t.max() / 1e6,
        "mean_new_borrowing_Mt": (f.borrow_t).mean() / 1e6,
        "mean_share_borrow": f.share_borrow.mean(),
        "mean_share_pay": f.share_pay.mean(),
        "mean_share_in_pool": f.share_in_pool.mean(),
        "max_gap": f.gap.abs().max(),
    }


def no_pool(rules):
    """Each ship complies alone: no pool, so no price to solve."""
    from src.model.market import cost_classes, run_all, aggregate, SPREAD
    types = ship_types()
    off = (np.arange(len(types)) + 0.5) / len(types)
    classes = [c for st, o in zip(types, off) for c in cost_classes(st, SPREAD, o)]
    f = aggregate(run_all(classes, Market(), replace(rules, pooling=False)))
    return f.assign(price=np.nan, gap=0.0)


def main(names=None):
    OUT.mkdir(exist_ok=True)
    exps = experiments()
    names = names or list(exps) + ["NoPool_R5", "NoPool_R0"]
    fleets, rows, p0 = [], [], None
    for name in names:
        print(f"\n=== {name} ===", flush=True)
        if name.startswith("NoPool"):
            f = no_pool(R5_FUELEU if name.endswith("R5") else R0_FREE).assign(experiment=name)
        else:
            types, rules = exps[name]
            eq = solve_equilibrium(types=types, rules=rules, p0=p0, max_iter=20)
            p0 = eq.prices
            f = eq.fleet.assign(experiment=name)
        fleets.append(f)
        rows.append(summarise(name, f, Market().beta))
        save(pd.concat(fleets), pd.DataFrame(rows))
        print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)


def save(fleet, summary):
    """Merge with earlier results so running a subset does not erase the others."""
    for new, path, key in [(fleet, OUT / "experiments_fleet.csv", "experiment"),
                           (summary, OUT / "experiments_summary.csv", "experiment")]:
        if path.exists():
            old = pd.read_csv(path, index_col=0 if path.name.endswith("fleet.csv") else None)
            old = old[~old[key].isin(new[key].unique())]
            new = pd.concat([old, new])
        new.to_csv(path, index=path.name.endswith("fleet.csv"))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
