"""Write the results of an experiment from its last checkpoint.

For a run that stopped before its stopping rule was met (in this project, `infl3_base_central`, which
was interrupted twice by restarts of the machine), the fleet is simulated once at the prices of the last
checkpoint and the results are written as for any run that reaches the iteration limit: the summary
records `converged` = False, the number of iterations completed, and the remaining market gaps.

Usage, from the repository root:
    python -m src.experiments.finish_run infl3_base_central 37
"""
import sys

import numpy as np
import pandas as pd

import src.experiments.run_2050 as R


def finish(name, iterations):
    exp = R.EXPERIMENTS[name]
    if R.YEARS[-1] != exp.horizon_end:
        raise SystemExit(f"{name} needs FUELEU_HORIZON_END={exp.horizon_end}")
    ck = pd.read_csv(R.CHECKPOINTS / f"{name}.csv")
    renew, mk = R.build(exp)
    eq = R.M.solve_equilibrium(market=mk, rules=exp.rules, renew=renew, p0=ck.price.to_numpy(),
                               m0=np.minimum(ck.ren_mult.to_numpy(), renew.cap_mult), max_iter=1, verbose=False)
    fleet = eq.fleet.copy()
    fleet.index.name = "year"
    fleet.to_csv(R.OUT / f"fleet_{name}.csv")
    row = R.summarise(name, eq, exp, mk.beta)
    row.update(converged=False, iterations=int(iterations), code_version=f"{row['code_version']}+finish_run")
    pd.DataFrame([row]).to_csv(R.OUT / f"summary_{name}.csv", index=False)
    print(pd.Series(row).to_string(), flush=True)
    print("largest renewable-market gap:", round(float(np.abs(fleet.ren_gap).max()), 3), flush=True)


if __name__ == "__main__":
    finish(sys.argv[1], sys.argv[2])
