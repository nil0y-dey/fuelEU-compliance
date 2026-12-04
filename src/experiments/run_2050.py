"""Ship-level market equilibria, 2025-2050, for the experiments in docs/analysis_plan.md.

Each experiment solves the joint pool and renewable-fuel market equilibrium for 2025-2055 (2051-2055
are run-out years; the h2060_ experiments extend them to 2060) and writes
    results/fleet_<name>.csv     fleet outcomes by year
    results/summary_<name>.csv   headline outcomes, 2025 fit and the code fingerprint
Interrupted runs resume from results/.checkpoints/<name>.csv.

Usage, from the repository root:
    python -m src.experiments.run_2050 --list
    python -m src.experiments.run_2050 base_central cumulative_central
    python -m src.experiments.run_2050 --collect      # results/summary.csv from all summary files

Starting values: the base case starts from a fixed path (below); every other experiment starts
from the base-case equilibrium. Starting values change the number of iterations, not the
equilibrium, except within the residual band of the 2043-2047 step years (docs/analysis_plan.md).
"""
from dataclasses import dataclass, field, replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

import src.model.market as M
from src.model.params import YEARS, REPORT_END, Market, Rules, FUELEU, b_max_path, C_BIO
from src.model.renewables import renewable_market, efuel_capacity, R_EFUEL, R_BIO

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
CHECKPOINTS = OUT / ".checkpoints"

NO_ESCALATION = replace(FUELEU, escalation=False)
CUMULATIVE = replace(FUELEU, cumulative_escalation=True)
INDEXED = replace(FUELEU, penalty_indexed=True)
TRANSFERABLE_BANK = replace(FUELEU, exit_loses_bank=False)

# Yearly probability of no pool access that gives a 2025 penalty-paying share of 2.1% and 4.6%
# (base: 0.075 for 3.6%).
ACCESS_LOSS_PAY2 = 0.039
ACCESS_LOSS_PAY4 = 0.108


@dataclass(frozen=True)
class Experiment:
    rules: Rules = FUELEU
    efuel: str = "central"                  # e-fuel cost path: low, central, high
    bio_growth: float = 2.0                 # biofuel volume in 2050 relative to 2035
    discount: float = 0.08                  # real discount rate
    efuel_capacity_PJ: float | None = None  # bio-equivalent PJ of e-fuel by 2050; None = unlimited
    capability_year: int = 2050             # year by which ships can run on 100% e-fuel
    rfnbo_subtarget: bool = False           # 2% RFNBO from 2034 (Art. 5(3))
    horizon_end: int = 2055                 # last model year (run-out years after 2050)
    market: dict = field(default_factory=dict)    # other Market settings
    numerics: dict = field(default_factory=dict)  # n_classes, n_sim, logit_scale


EXPERIMENTS = {
    # Escalation (RQ2)
    "base_central": Experiment(),
    "noescalation_central": Experiment(rules=NO_ESCALATION),
    "cumulative_central": Experiment(rules=CUMULATIVE),
    "cumulative_high": Experiment(rules=CUMULATIVE, efuel="high"),
    "fixedaccess_base_central": Experiment(market={"access_persistent": True}),
    "fixedaccess_noescalation_central": Experiment(rules=NO_ESCALATION, market={"access_persistent": True}),
    "fixedaccess_cumulative_central": Experiment(rules=CUMULATIVE, market={"access_persistent": True}),
    # Penalty and e-fuel cost (RQ1)
    "base_low": Experiment(efuel="low"),
    "base_high": Experiment(efuel="high"),
    "indexed_central": Experiment(rules=INDEXED),
    "indexed_high": Experiment(rules=INDEXED, efuel="high"),
    # Supply and capability (RQ1)
    "efuelcap_central": Experiment(efuel_capacity_PJ=400.0),
    "capslow_central": Experiment(capability_year=2055),
    "capfast_central": Experiment(capability_year=2045),
    "rfnbo_central": Experiment(rfnbo_subtarget=True),
    "bio1x_central": Experiment(bio_growth=1.0),
    "bio3x_central": Experiment(bio_growth=3.0),
    # Other
    "discount5_central": Experiment(discount=0.05),
    "transferable_central": Experiment(rules=TRANSFERABLE_BANK),
    # Calibration range for the penalty-paying share
    "pay2_base_central": Experiment(market={"access_loss": ACCESS_LOSS_PAY2}),
    "pay2_cumulative_central": Experiment(rules=CUMULATIVE, market={"access_loss": ACCESS_LOSS_PAY2}),
    "pay4_base_central": Experiment(market={"access_loss": ACCESS_LOSS_PAY4}),
    "pay4_cumulative_central": Experiment(rules=CUMULATIVE, market={"access_loss": ACCESS_LOSS_PAY4}),
    "pay2_noescalation_central": Experiment(rules=NO_ESCALATION, market={"access_loss": ACCESS_LOSS_PAY2}),
    "pay4_noescalation_central": Experiment(rules=NO_ESCALATION, market={"access_loss": ACCESS_LOSS_PAY4}),
    # Inflation that erodes the nominal penalty (base 2%; the indexed penalty is the 0% case)
    "infl1_base_central": Experiment(market={"inflation": 0.01}),
    "infl3_base_central": Experiment(market={"inflation": 0.03}),
    # Horizon check: run-out years to 2060 instead of 2055
    "h2060_base_central": Experiment(horizon_end=2060),
    "h2060_indexed_central": Experiment(rules=INDEXED, horizon_end=2060),
    "h2060_cumulative_central": Experiment(rules=CUMULATIVE, horizon_end=2060),
    # Numerical checks
    "smooth05_base_central": Experiment(numerics={"logit_scale": 0.5}),
    "smooth05_cumulative_central": Experiment(rules=CUMULATIVE, numerics={"logit_scale": 0.5}),
    "smooth2_base_central": Experiment(numerics={"logit_scale": 2.0}),
    "classes7_base_central": Experiment(numerics={"n_classes": 7}),
    "classes7_cumulative_central": Experiment(rules=CUMULATIVE, numerics={"n_classes": 7}),
}


def code_fingerprint():
    """SHA-256 (first 12 characters) of the source code that produces these results."""
    h = hashlib.sha256()
    for name in ("params", "renewables", "ship_dp", "market"):
        h.update((ROOT / "src" / "model" / f"{name}.py").read_bytes())
    h.update(Path(__file__).resolve().read_bytes())
    return h.hexdigest()[:12]


def build(exp: Experiment):
    M.set_numerics(**exp.numerics)
    k = None if exp.efuel_capacity_PJ is None else efuel_capacity(exp.efuel_capacity_PJ)
    renew = renewable_market(exp.efuel, exp.bio_growth, efuel_K=k)
    mk = dict(exp.market, beta=1 / (1 + exp.discount), b_max=b_max_path(exp.capability_year))
    if exp.rfnbo_subtarget:
        prem = renew.cap_mult * C_BIO
        prem = np.where(np.isfinite(prem), prem, prem[np.isfinite(prem)][0])
        mk.update(rfnbo_floor=np.where(YEARS >= 2034, 0.02 * R_EFUEL / R_BIO, 0.0), rfnbo_premium=prem)
    return renew, Market(**mk)


def _fit(x):
    """A price path from a run with another horizon, cut or extended (last value) to YEARS."""
    x = np.asarray(x, float)[:len(YEARS)]
    return np.concatenate([x, np.full(len(YEARS) - len(x), x[-1])])


def start_values(name, renew):
    ck = CHECKPOINTS / f"{name}.csv"
    if ck.exists():
        d = pd.read_csv(ck)
        return d.price.to_numpy(), np.minimum(d.ren_mult.to_numpy(), renew.cap_mult), 0.15
    base = OUT / "fleet_base_central.csv"
    if name != "base_central" and base.exists():
        d = pd.read_csv(base)
        return _fit(d.price), np.minimum(_fit(d.ren_mult), renew.cap_mult), 0.25
    p0 = np.where(YEARS < 2030, 208.0, np.where(YEARS < 2040, 220.0, 420.0))
    m0 = np.minimum(np.where(YEARS < 2040, 1.0, 1.5), renew.cap_mult)
    return p0, m0, 0.5


def summarise(name, eq, exp, beta):
    f = eq.fleet
    y = f.index.to_numpy()
    rep = y <= REPORT_END
    post = rep & (y >= 2040)
    clear = post & ((y < 2043) | (y > 2047))
    req = lambda m: f.gap_t[m].sum() + f.bio_abate_t[m].sum()
    payers = (f.share_pay * f.ships)[post].sum()
    costs = f[["cost_bio", "cost_ets", "cost_fee", "cost_pool_net", "cost_penalty", "cost_bank_credit"]].sum(1)
    out = {"experiment": name, "code_version": code_fingerprint(),
           "converged": eq.converged, "iterations": eq.iterations,
           "max_pool_gap_2040_50": float(np.abs(f.gap[post]).max()),
           "max_pool_gap_outside_2043_47": float(np.abs(f.gap[rep & ((y < 2043) | (y > 2047))]).max()),
           "efuel": exp.efuel, "bio_growth": exp.bio_growth, "discount": exp.discount,
           "price_2025": f.price.loc[2025], "share_in_pool_2025": f.share_in_pool.loc[2025],
           "share_pay_2025": f.share_pay.loc[2025], "share_borrow_2025": f.share_borrow.loc[2025]}
    for yr in (2030, 2035, 2040, 2045, 2050):
        out[f"price_{yr}"] = f.price.loc[yr]
    out.update({
        "gap_Mt_2040_50": f.gap_t[post].sum() / 1e6,
        "gap_share_2040_50": f.gap_t[post].sum() / req(post),
        "gap_Mt_excl_2043_47": f.gap_t[clear].sum() / 1e6,
        "gap_share_excl_2043_47": f.gap_t[clear].sum() / req(clear),
        "share_pay_2045": f.share_pay.loc[2045],
        "repeat_payer_share_2040_50": f.payer_repeat[post].sum() / payers if payers > 0 else 0.0,
        "mean_multiplier_paid_2040_50": f.escal_paid[post].sum() / payers if payers > 0 else np.nan,
        "bank_2039_Mt": f.fleet_bank_t.loc[2039] / 1e6,
        "bank_2044_Mt": f.fleet_bank_t.loc[2044] / 1e6,
        "pv_cost_2025_50_bn": float((costs * beta ** (y - 2025))[rep].sum() / 1e9),
        "pv_penalties_2025_50_bn": float((f.cost_penalty * beta ** (y - 2025))[rep].sum() / 1e9),
    })
    return out


def run(name):
    if (OUT / f"summary_{name}.csv").exists():
        print(f"{name}: already done", flush=True)
        return
    exp = EXPERIMENTS[name]
    if YEARS[-1] != exp.horizon_end:
        raise SystemExit(f"{name} needs FUELEU_HORIZON_END={exp.horizon_end}")
    renew, mk = build(exp)
    p0, m0, step = start_values(name, renew)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    print(f"{name}: code {code_fingerprint()}", flush=True)
    eq = M.solve_equilibrium(market=mk, rules=exp.rules, p0=p0, m0=m0, renew=renew, max_iter=30, step=step,
                             checkpoint=CHECKPOINTS / f"{name}.csv")
    fleet = eq.fleet.copy()
    fleet.index.name = "year"
    fleet.to_csv(OUT / f"fleet_{name}.csv")
    row = summarise(name, eq, exp, mk.beta)
    pd.DataFrame([row]).to_csv(OUT / f"summary_{name}.csv", index=False)
    print(pd.Series(row).to_string(), flush=True)


def collect():
    rows = [pd.read_csv(OUT / f"summary_{n}.csv") for n in EXPERIMENTS if (OUT / f"summary_{n}.csv").exists()]
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(OUT / "summary.csv", index=False)
    print(d[["experiment", "converged", "gap_Mt_2040_50", "gap_Mt_excl_2043_47", "price_2045"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args == ["--list"]:
        print("\n".join(EXPERIMENTS))
    elif args == ["--collect"]:
        collect()
    else:
        for n in args:
            h = EXPERIMENTS[n].horizon_end
            if h == YEARS[-1]:
                run(n)
            else:   # another horizon: run in a new process, since YEARS is fixed at import
                subprocess.run([sys.executable, "-m", "src.experiments.run_2050", n], cwd=ROOT, check=True,
                               env={**os.environ, "FUELEU_HORIZON_END": str(h)})
