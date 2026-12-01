"""Layer-1 experiments of the locked analysis plan v2 (docs/analysis_plan.md, section 5).

Each experiment is one ship-level market equilibrium for 2025-2055 (results reported to 2050).
Run from the repository root, one experiment at a time (about 1 hour each with 2 CPUs):
    python -m src.experiments.run_2050 E2_central
    python -m src.experiments.run_2050 --list
Outputs: results/eq2050_<name>.csv (fleet by year) and results/eq2050_summary.csv (one row each).
"""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from src.model.params import YEARS, REPORT_END, Market, FUELEU, PROC, penalty_per_t, b_max_path, C_BIO
import src.model.market as M
from src.model.market import solve_equilibrium
from src.model.renewables import renewable_market, abatement_cost_per_t, efuel_capacity, R_EFUEL, R_BIO

OUT = Path(__file__).resolve().parents[2] / "results"
TRANSFERABLE = replace(FUELEU, exit_loses_bank=False)

CUMULATIVE = replace(FUELEU, cumulative_escalation=True)
INDEXED = replace(FUELEU, penalty_indexed=True)   # constant real value; an energy-cost index is the same here,
                                                  # because fuel prices are flat in real terms in all scenarios

# yearly access-loss probability that reproduces a 2025 penalty-paying share of 2.1% / 4.2% (calibrated 1 Dec 2026).
# 4.2% is the most this mechanism yields: ships without pool access borrow instead (2% cap covers 2025 deficits).
ACCESS_FOR_PAY = {2: 0.039, 4: 0.108}

# name: (rules, e-fuel scenario, biofuel growth, discount rate, Market overrides, renewable-market overrides)
EXPERIMENTS = {
    # Gate 1 / RQ2
    "E2_central": (FUELEU, "central", 2.0, 0.08, {}, {}),
    "E4_noescalation_central": (replace(FUELEU, escalation=False), "central", 2.0, 0.08, {}, {}),
    "E4_cumulative_central": (CUMULATIVE, "central", 2.0, 0.08, {}, {}),
    # RQ1
    "E2_high": (FUELEU, "high", 2.0, 0.08, {}, {}),
    "E2_low": (FUELEU, "low", 2.0, 0.08, {}, {}),
    "E3_indexed_central": (INDEXED, "central", 2.0, 0.08, {}, {}),
    "E3_indexed_high": (INDEXED, "high", 2.0, 0.08, {}, {}),
    # RQ2 robustness
    "E4_cumulative_high": (CUMULATIVE, "high", 2.0, 0.08, {}, {}),
    "P_persist_central": (FUELEU, "central", 2.0, 0.08, {"access_persistent": True}, {}),
    "P_persist_cumulative_central": (CUMULATIVE, "central", 2.0, 0.08, {"access_persistent": True}, {}),
    # RQ3 (secondary)
    "E5_transferable_central": (TRANSFERABLE, "central", 2.0, 0.08, {}, {}),
    # RQ1 robustness requested by referees
    "S_efuelcap_central": (FUELEU, "central", 2.0, 0.08, {}, {"efuel_K": "cap400"}),
    "S_capfast_central": (FUELEU, "central", 2.0, 0.08, {"b_max": "reach2045"}, {}),
    "S_capslow_central": (FUELEU, "central", 2.0, 0.08, {"b_max": "reach2055"}, {}),
    "S_rfnbo_central": (FUELEU, "central", 2.0, 0.08, {"rfnbo": True}, {}),
    "E6_bio1x_central": (FUELEU, "central", 1.0, 0.08, {}, {}),
    "E6_bio3x_central": (FUELEU, "central", 3.0, 0.08, {}, {}),
    "E6_r5_central": (FUELEU, "central", 2.0, 0.05, {}, {}),
    # Round-2 referee checks: escalation trio under the fixed non-pooling share (referee 2, R2)
    "P_persist_noescalation_central": (replace(FUELEU, escalation=False), "central", 2.0, 0.08,
                                       {"access_persistent": True}, {}),
    # numerics and selection (referee 1, #2-3): smoothing halved and doubled, cost classes doubled
    "N_smooth05_central": (FUELEU, "central", 2.0, 0.08, {"numerics": {"logit": 0.5}}, {}),
    "N_smooth05_cumulative_central": (CUMULATIVE, "central", 2.0, 0.08, {"numerics": {"logit": 0.5}}, {}),
    "N_smooth2_central": (FUELEU, "central", 2.0, 0.08, {"numerics": {"logit": 2.0}}, {}),
    "N_classes10_central": (FUELEU, "central", 2.0, 0.08, {"numerics": {"classes": 10}}, {}),
    "N_classes10_cumulative_central": (CUMULATIVE, "central", 2.0, 0.08, {"numerics": {"classes": 10}}, {}),
    # calibration range for the penalty-paying share (referee 1, #6): 2% and 5% instead of 3.5%
    "C_pay2_central": (FUELEU, "central", 2.0, 0.08, {"access_loss": ACCESS_FOR_PAY[2]}, {}),
    "C_pay2_cumulative_central": (CUMULATIVE, "central", 2.0, 0.08, {"access_loss": ACCESS_FOR_PAY[2]}, {}),
    "C_pay4_central": (FUELEU, "central", 2.0, 0.08, {"access_loss": ACCESS_FOR_PAY[4]}, {}),
    "C_pay4_cumulative_central": (CUMULATIVE, "central", 2.0, 0.08, {"access_loss": ACCESS_FOR_PAY[4]}, {}),
}


def build(name):
    rules, scen, growth, r, mk_kw, rn_kw = EXPERIMENTS[name]
    rn = dict(rn_kw)
    if rn.get("efuel_K") == "cap400":
        rn["efuel_K"] = efuel_capacity(400.0)
    renew = renewable_market(scen, growth, **rn)
    mk = dict(mk_kw)
    num = mk.pop("numerics", {})
    if "logit" in num:                       # scale both smoothing parameters
        M.LOGIT_B, M.LOGIT_BANK = 0.02 * num["logit"], 0.05 * num["logit"]
    if "classes" in num:
        M.N_CLASSES = num["classes"]
        M.QUANTILES = (np.arange(M.N_CLASSES) + 0.5) / M.N_CLASSES
    if "b_max" in mk:
        mk["b_max"] = b_max_path(int(mk["b_max"][-4:]))
    if mk.pop("rfnbo", False):           # 2% RFNBO from 2034 (Art. 5(3)), bought at the e-fuel premium
        floor = np.where(YEARS >= 2034, 0.02 * R_EFUEL / R_BIO, 0.0)
        prem = renew.cap_mult * C_BIO
        prem = np.where(np.isfinite(prem), prem, prem[np.isfinite(prem)][0])
        mk.update(rfnbo_floor=floor, rfnbo_premium=prem)
    return rules, renew, Market(beta=1 / (1 + r), **mk)


def start_values(renew, name=None):
    """Warm start: the calibrated 2025-2039 prices, then a guess near the e-fuel ceiling."""
    p0 = np.full(len(YEARS), 420.0)
    m0 = np.minimum(np.where(YEARS >= 2040, 2.0, 1.0), renew.cap_mult)
    f = PROC / "equilibrium_fleet_2039_v1.csv"
    if f.exists():
        old = pd.read_csv(f).price.to_numpy()
        p0[:len(old)] = old
    ck = OUT / f"checkpoint_{name}.csv"
    if name and ck.exists() and not (OUT / f"eq2050_{name}.csv").exists():   # resume an interrupted run
        d = pd.read_csv(ck)
        return d.price.to_numpy(), np.minimum(d.ren_mult.to_numpy(), renew.cap_mult)
    prev = OUT / "eq2050_E2_central.csv"
    if prev.exists():                                   # later experiments start from the base case
        d = pd.read_csv(prev)
        p0, m0 = d.price.to_numpy(), np.minimum(d.ren_mult.to_numpy(), renew.cap_mult)
    return p0, m0


def summarise(name, eq, rules, renew, beta):
    f = eq.fleet.reset_index()
    rep = f.year <= REPORT_END
    disc = beta ** (f.year - 2025)
    cost_cols = ["cost_bio", "cost_ets", "cost_fee", "cost_pool_net", "cost_penalty", "cost_bank_credit"]
    pv = (f[cost_cols].sum(1) * disc)[rep].sum() / 1e9
    y40 = rep & (f.year >= 2040)
    pay = f.share_pay.where(f.share_pay > 0)
    return {"experiment": name, "converged": eq.converged, "iterations": eq.iterations,
            "efuel": renew.scenario, "bio_growth": renew.growth,
            "price_2025": f.price[0], "share_in_pool_2025": f.share_in_pool[0], "share_borrow_2025": f.share_borrow[0],
            "price_2026": f.price[1],
            "price_2035": f.price[f.year == 2035].item(), "price_2040": f.price[f.year == 2040].item(),
            "price_2045": f.price[f.year == 2045].item(), "price_2050": f.price[f.year == 2050].item(),
            "gap_Mt_2040_50": f.gap_t[y40].sum() / 1e6,
            "gap_share_2040_50": f.gap_t[y40].sum() / (f.gap_t[y40].sum() + f.bio_abate_t[y40].sum()),
            "share_pay_2045": f.share_pay[f.year == 2045].item(),
            "repeat_payers_share_2040_50": (f.payer_repeat[y40].sum() / (f.share_pay[y40] * f.ships[y40]).sum())
            if (f.share_pay[y40] > 0).any() else 0.0,
            "mean_multiplier_paid_2040_50": (f.escal_paid[y40].sum() / (f.share_pay[y40] * f.ships[y40]).sum())
            if (f.share_pay[y40] > 0).any() else np.nan,
            "bank_2039_Mt": f.fleet_bank_t[f.year == 2039].item() / 1e6,
            "pv_cost_2025_50_bn": pv}


def run(name):
    if (OUT / f"eq2050_{name}.csv").exists():
        print(f"{name}: done, skipped", flush=True)
        return
    rules, renew, mk = build(name)
    p0, m0 = start_values(renew, name)
    resumed = (OUT / f"checkpoint_{name}.csv").exists() and not (OUT / f"eq2050_{name}.csv").exists()
    eq = solve_equilibrium(market=mk, rules=rules, p0=p0, m0=m0, renew=renew, max_iter=30,
                           step=0.15 if resumed else 0.5,
                           checkpoint=OUT / f"checkpoint_{name}.csv")
    OUT.mkdir(exist_ok=True)
    eq.fleet.to_csv(OUT / f"eq2050_{name}.csv")
    row = summarise(name, eq, rules, renew, mk.beta)
    pd.DataFrame([row]).to_csv(OUT / f"summary_{name}.csv", index=False)   # one file per run: no clashes in git
    summ = OUT / "eq2050_summary.csv"
    rows = pd.read_csv(summ).to_dict("records") if summ.exists() else []
    rows = [x for x in rows if x["experiment"] != name] + [row]
    pd.DataFrame(rows).to_csv(summ, index=False)
    print(pd.Series(row).to_string(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "--list":
        print("\n".join(EXPERIMENTS))
    else:
        for n in sys.argv[1:]:
            run(n)
