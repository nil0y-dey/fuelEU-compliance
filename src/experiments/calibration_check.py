"""Two checks at the base-case equilibrium prices.

1. How the 2025 calibration targets respond to each calibrated parameter: the fleet is simulated at the
   base-case price paths with one parameter changed at a time (and once with the 2025 pool price 5%
   higher, which shows how strongly the pool balance responds to the price).
2. The exit rate of the banks that ships hold: the exit probability of each class weighted by the bank
   it holds at the end of each year, which the fleet bank model approximates by one rate.

Writes results/calibration_check.csv and results/bank_exit_rate.csv. Needs results/fleet_base_central.csv.
Usage, from the repository root:
    python -m src.experiments.calibration_check
"""
from dataclasses import replace
from pathlib import Path

import pandas as pd

import src.model.market as M
from src.model.params import ship_types
from src.experiments.run_2050 import EXPERIMENTS, build

OUT = Path(__file__).resolve().parents[2] / "results"


def main():
    exp = EXPERIMENTS["base_central"]
    stored = pd.read_csv(OUT / "fleet_base_central.csv").set_index("year")
    _, mk0 = build(exp)
    mk0 = replace(mk0, pool_price=stored.price.to_numpy(), ren_mult=stored.ren_mult.to_numpy())
    price_up = stored.price.to_numpy().copy()
    price_up[0] *= 1.05
    cases = [("base", M.SPREAD, mk0),
             ("pool price 2025 +5%", M.SPREAD, replace(mk0, pool_price=price_up)),
             ("cost spread 0.08", 0.08, mk0), ("cost spread 0.12", 0.12, mk0),
             ("pool fee 50", M.SPREAD, replace(mk0, pool_fee=50.0)),
             ("pool fee 200", M.SPREAD, replace(mk0, pool_fee=200.0)),
             ("theta 0.05", M.SPREAD, replace(mk0, access_loss=0.05)),
             ("theta 0.10", M.SPREAD, replace(mk0, access_loss=0.10))]
    # Each case is saved as soon as it is done, so an interrupted run continues where it stopped.
    part = OUT / ".checkpoints" / "calibration_check_partial.csv"
    part.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(part) if part.exists() else pd.DataFrame()
    base_sim = None
    for label, spread, mk in cases:
        if label != "base" and len(done) and label in set(done.case):
            continue
        sim = M.run_all(M.fleet_classes(mk, spread), mk, exp.rules)
        if label == "base":
            base_sim = sim
            if len(done) and label in set(done.case):
                continue
        f = M.aggregate(sim).loc[2025]
        row = {"case": label, "share_in_pool": f.share_in_pool, "share_pay": f.share_pay,
               "share_borrow": f.share_borrow,
               "pool_imbalance": (f.demand_t - f.supply_t) / (f.demand_t + f.supply_t)}
        print(row, flush=True)
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        done.to_csv(part, index=False)
    order = [c[0] for c in cases]
    done.set_index("case").loc[order].reset_index().to_csv(OUT / "calibration_check.csv", index=False)
    part.unlink()

    hazard = {t.name: t.exit_hazard for t in ship_types()}
    s = base_sim.assign(h=base_sim["type"].map(hazard), bank=base_sim.mean_bank_t * base_sim.weight)
    g = s.assign(bh=s.bank * s.h).groupby("year")[["bank", "bh"]].sum()
    out = pd.DataFrame({"fleet_bank_t": g.bank, "bank_weighted_exit_rate": g.bh / g.bank})
    out.to_csv(OUT / "bank_exit_rate.csv")
    rep = out.loc[:2050]
    print("bank-weighted exit rate, 2025-2050:", round(float(rep.fleet_bank_t @ rep.bank_weighted_exit_rate
                                                             / rep.fleet_bank_t.sum()), 3))


if __name__ == "__main__":
    main()
