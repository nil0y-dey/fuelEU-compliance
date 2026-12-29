"""Market equilibria of the ship model for the scenarios of the paper.

Each scenario solves the pool market and the renewable fuel market together for 2025-2055 (the years after
2050 are run-out years) and writes
    results/fleet_<name>.csv    outcomes of the fleet by year
    results/summary.csv         one row of headline outcomes per scenario
An interrupted run continues from results/.checkpoints/<name>.csv.

Usage, from the repository root:
    python -m src.experiments.run_scenarios --list
    python -m src.experiments.run_scenarios base indexed cumulative
    python -m src.experiments.run_scenarios --all

Run `base` first: the other scenarios start from its prices. The markets balance only approximately, so the
result depends slightly on the starting prices. Solved from the fixed starting prices below, the base case has
an abatement gap that is 3.5% larger than the stored one (scenario `check_start`).
"""
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

import src.model.market as M
from src.model.params import C_BIO, FUELEU, REPORT_END, YEARS, Market, Rules, b_max_path, ets_price_path
from src.model.renewables import R_BIO, R_EFUEL, efuel_capacity, renewable_market

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results"
CHECKPOINTS = OUT / ".checkpoints"

INDEXED = replace(FUELEU, penalty_indexed=True)
NO_ESCALATION = replace(FUELEU, escalation=False)
CUMULATIVE = replace(FUELEU, cumulative_escalation=True)


@dataclass(frozen=True)
class Scenario:
    rules: Rules = FUELEU
    efuel: str = "central"                  # e-fuel cost: low, central, high
    ets_2050: float = 80.0                  # EU ETS price in 2050 (2025 euros)
    bio_growth: float = 2.0                 # biofuel volume in 2050 relative to 2035
    discount: float = 0.08                  # real discount rate
    conversion_year: int = 2050             # year from which ships can run entirely on e-fuel
    efuel_limit_PJ: float | None = None     # e-fuel supply in 2050 (biofuel-equivalent PJ); None = no limit
    efuel_quota: bool = False               # 2% of energy from e-fuel from 2034 (Art. 5(3))
    bio_elasticity: float = 2.0             # supply elasticity of biofuel
    cost_spread: float = M.SPREAD           # cost differences between ships (standard deviation)
    lng_factor: float = 1.0                 # number of LNG ships relative to 2025 (total fleet unchanged)
    separate_fuels: bool = False            # separate markets for biofuel and e-fuel
    horizon_end: int = 2055                 # last year of the model
    start: str | None = "base"              # scenario whose prices are the starting prices; None = fixed prices
    market: dict = field(default_factory=dict)    # other Market settings
    numerics: dict = field(default_factory=dict)  # settings of market.set_numerics


def _escalation_trio(prefix, market):
    """The three escalation rules under one assumption about pool access."""
    return {f"{prefix}_no_escalation": Scenario(rules=NO_ESCALATION, market=market),
            prefix: Scenario(market=market),
            f"{prefix}_cumulative": Scenario(rules=CUMULATIVE, market=market)}


SCENARIOS = {
    "base": Scenario(),
    # RQ1: penalty design and e-fuel cost (Table 3)
    "efuel_low": Scenario(efuel="low"),
    "efuel_high": Scenario(efuel="high"),
    "indexed": Scenario(rules=INDEXED),
    "indexed_efuel_high": Scenario(rules=INDEXED, efuel="high"),
    # RQ1: inflation and EU ETS price (Figure 4)
    "inflation1": Scenario(market={"inflation": 0.01}),
    "inflation3": Scenario(market={"inflation": 0.03}),
    "ets40": Scenario(ets_2050=40.0),
    "ets40_inflation1": Scenario(ets_2050=40.0, market={"inflation": 0.01}),
    "ets40_inflation3": Scenario(ets_2050=40.0, market={"inflation": 0.03}),
    "ets40_indexed": Scenario(rules=INDEXED, ets_2050=40.0),
    "ets160": Scenario(ets_2050=160.0),
    "ets160_inflation1": Scenario(ets_2050=160.0, market={"inflation": 0.01}),
    "ets160_inflation3": Scenario(ets_2050=160.0, market={"inflation": 0.03}),
    "ets160_indexed": Scenario(rules=INDEXED, ets_2050=160.0),
    # RQ2: escalation, with other assumptions about ships without pool access (Table 4)
    "no_escalation": Scenario(rules=NO_ESCALATION),
    "cumulative": Scenario(rules=CUMULATIVE),
    **_escalation_trio("access039", {"access_loss": 0.039}),
    **_escalation_trio("access108", {"access_loss": 0.108}),
    **_escalation_trio("access_fixed", {"access_persistent": True}),
    # Other assumptions (Table 5)
    "biofuel_flat": Scenario(bio_growth=1.0),
    "biofuel_triple": Scenario(bio_growth=3.0),
    "conversion2045": Scenario(conversion_year=2045),
    "conversion2055": Scenario(conversion_year=2055),
    "efuel_quota": Scenario(efuel_quota=True),
    "efuel_limited": Scenario(efuel_limit_PJ=400.0),
    "elasticity1": Scenario(bio_elasticity=1.0),
    "elasticity4": Scenario(bio_elasticity=4.0),
    "spread05": Scenario(cost_spread=0.05),
    "spread15": Scenario(cost_spread=0.15),
    "lng_double": Scenario(lng_factor=2.0),
    "lng_double_indexed": Scenario(lng_factor=2.0, rules=INDEXED, start="indexed"),
    "lng_double_cumulative": Scenario(lng_factor=2.0, rules=CUMULATIVE, start="cumulative"),
    "discount5": Scenario(discount=0.05),
    "no_margin": Scenario(market={"phi": 0.0}),
    # Numerical checks (Table B.1)
    "check_classes7": Scenario(numerics={"n_classes": 7}),
    "check_choice_half": Scenario(numerics={"logit_scale": 0.5}),
    "check_choice_double": Scenario(numerics={"logit_scale": 2.0}),
    "check_horizon2060": Scenario(horizon_end=2060),
    "check_shares12": Scenario(numerics={"coarse_shares": True}),
    "check_start": Scenario(start=None),
    # Separate markets for biofuel and e-fuel (Table B.3)
    "fuels_base": Scenario(separate_fuels=True),
    "fuels_indexed": Scenario(separate_fuels=True, rules=INDEXED, start="indexed"),
    "fuels_no_escalation": Scenario(separate_fuels=True, rules=NO_ESCALATION, start="no_escalation"),
    "fuels_cumulative": Scenario(separate_fuels=True, rules=CUMULATIVE, start="cumulative"),
    "fuels_efuel_high": Scenario(separate_fuels=True, efuel="high", start="efuel_high"),
    "fuels_indexed_efuel_high": Scenario(separate_fuels=True, rules=INDEXED, efuel="high", start="indexed_efuel_high"),
    "fuels_inflation3": Scenario(separate_fuels=True, market={"inflation": 0.03}, start="inflation3"),
}


def build(sc: Scenario):
    """Renewable fuel supply and market settings of a scenario; also sets the numerical settings."""
    M.set_numerics(**sc.numerics)
    ets = ets_price_path(sc.ets_2050)
    limit = None if sc.efuel_limit_PJ is None else efuel_capacity(sc.efuel_limit_PJ)
    renew = renewable_market(sc.efuel, sc.bio_growth, eps=sc.bio_elasticity, efuel_K=limit, ets_price=ets)
    settings = dict(sc.market, ets_price=ets, beta=1 / (1 + sc.discount), b_max=b_max_path(sc.conversion_year))
    if sc.separate_fuels:
        settings.update(efuel_mult=renew.cap_mult)
    if sc.efuel_quota:
        premium = renew.cap_mult * C_BIO
        premium = np.where(np.isfinite(premium), premium, premium[np.isfinite(premium)][0])
        settings.update(rfnbo_floor=np.where(YEARS >= 2034, 0.02 * R_EFUEL / R_BIO, 0.0), rfnbo_premium=premium)
    return renew, Market(**settings)


def _fit(path):
    """A price path from a run with another horizon, cut or extended (last value) to YEARS."""
    path = np.asarray(path, float)[:len(YEARS)]
    return np.concatenate([path, np.full(len(YEARS) - len(path), path[-1])])


def start_values(name, renew, start="base"):
    """Starting prices: the last checkpoint, else the prices of the scenario `start`, else fixed prices."""
    for path, step in [(CHECKPOINTS / f"{name}.csv", 0.15), (OUT / f"fleet_{start}.csv", 0.25)]:
        if path.exists():
            d = pd.read_csv(path)
            return _fit(d.price), np.minimum(_fit(d.ren_mult), renew.cap_mult), step
    price = np.where(YEARS < 2030, 208.0, np.where(YEARS < 2040, 220.0, 420.0))
    return price, np.minimum(np.where(YEARS < 2040, 1.0, 1.5), renew.cap_mult), 0.5


def summarise(name, fleet, beta, converged, rounds):
    """Headline outcomes of a scenario from the fleet outcomes by year."""
    f = fleet
    y = f.index.to_numpy()
    reported = y <= REPORT_END
    late = reported & (y >= 2040)
    payers = (f.share_pay * f.ships)[late].sum()
    cost = f[["cost_bio", "cost_ets", "cost_fee", "cost_pool_net", "cost_penalty"]].sum(axis=1)
    pv = lambda x: float((x * beta ** (y - 2025.0))[reported].sum() / 1e9)
    gap = f.gap_t[late].sum()
    out = {"scenario": name}
    out.update({f"price_{yr}": f.price.loc[yr] for yr in (2025, 2030, 2035, 2040, 2045, 2050)})
    out.update({
        "gap_Mt_2040_50": gap / 1e6,
        "gap_share_2040_50": gap / (gap + f.bio_abate_t[late].sum()),
        "share_pool_2025": f.share_in_pool.loc[2025], "share_pay_2025": f.share_pay.loc[2025],
        "share_borrow_2025": f.share_borrow.loc[2025], "share_pay_2045": f.share_pay.loc[2045],
        "payers_paid_year_before_2040_50": f.payer_repeat[late].sum() / payers,
        "payers_paid_any_earlier_year_2040_50": f.payer_earlier[late].sum() / payers,
        "mean_multiplier_paid_2040_50": f.escal_paid[late].sum() / payers,
        "bank_2044_Mt": f.fleet_bank_t.loc[2044] / 1e6,
        "pv_cost_2025_50_bn": pv(cost), "pv_penalties_2025_50_bn": pv(f.cost_penalty),
        "max_pool_imbalance_2040_50": f.gap[late].abs().max(),
        "max_fuel_imbalance_2025_50": f.ren_gap[reported].abs().max(),
        "all_markets_cleared": converged, "rounds": rounds})
    return out


def save_summary(row):
    path = OUT / "summary.csv"
    d = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        d = pd.concat([old[old.scenario != row["scenario"]], d], ignore_index=True)
    order = {n: i for i, n in enumerate(SCENARIOS)}
    d.sort_values("scenario", key=lambda s: s.map(order)).to_csv(path, index=False)


def run(name):
    if (OUT / f"fleet_{name}.csv").exists():
        print(f"{name}: results exist", flush=True)
        return
    sc = SCENARIOS[name]
    renew, market = build(sc)
    price, mult, step = start_values(name, renew, sc.start)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    print(name, flush=True)
    eq = M.solve_equilibrium(market=market, rules=sc.rules, p0=price, m0=mult, renew=renew, spread=sc.cost_spread,
                             types=M.fleet_types(sc.lng_factor), max_iter=30, step=step,
                             checkpoint=CHECKPOINTS / f"{name}.csv")
    fleet = eq.fleet.rename_axis("year")
    fleet.to_csv(OUT / f"fleet_{name}.csv")
    row = summarise(name, fleet, market.beta, eq.converged, eq.iterations)
    save_summary(row)
    print(pd.Series(row).to_string(), flush=True)


def in_horizon(name, module, *args):
    """Run `module` for a scenario whose horizon differs from this process, in a new process."""
    subprocess.run([sys.executable, "-m", module, *args, name], cwd=ROOT, check=True,
                   env={**os.environ, "FUELEU_HORIZON_END": str(SCENARIOS[name].horizon_end)})


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args == ["--list"]:
        print("\n".join(SCENARIOS))
    else:
        for n in (list(SCENARIOS) if args == ["--all"] else args):
            if SCENARIOS[n].horizon_end == YEARS[-1]:
                run(n)
            else:
                in_horizon(n, "src.experiments.run_scenarios")
