"""Calibrate the shock process for ship energy use and GHG intensity from the MRV panel.

Run from the repository root, after src/data_process.py:
    python src/calibrate_shocks.py

Reads   data/processed/mrv_panel.csv.gz
Writes  data/processed/shock_params.csv        parameters for the model, with sample notes
        data/processed/shock_year_effects.csv  common (year) and ship-type-by-year effects
        data/processed/shock_attrition.csv     exit rates and survivor check

Model (proposal v2, Section 5):
    ln E_it = mu_i + delta_{k(i),t} + u_it,     u_it = rho * u_i,t-1 + e_it
    delta_{k,t} = eta_t + tau_{k,t}             eta_t: common to all ships; tau: ship-type deviation
E_it is a ship's energy in FuelEU scope. mu_i (ship effect) absorbs size and deployment level;
delta absorbs everything that moves a whole ship type in a year (markets, COVID, Red Sea rerouting).
The residual u_it is the ship's own uncertainty. Its innovation e_it, the year-on-year changes in
eta and tau, and their variance shares are the model's shock parameters.

Public MRV has no port calls, so deliberate redeployment of a single ship cannot be separated from
random variation; the idiosyncratic part is therefore an upper bound on true uncertainty.
With ship effects in a short panel, the AR(1) coefficient rho is biased downwards (Nickell bias);
treat rho close to 0 as "no persistence beyond the ship effect", not as true mean reversion.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

MIN_SCOPE_FUEL_T = 200          # drop ship-years with < 200 t fuel in FuelEU scope (tiny, noisy)
SPECIAL_YEARS = {2020: "COVID", 2021: "COVID", 2024: "Red Sea rerouting"}


def load() -> pd.DataFrame:
    p = pd.read_csv(PROC / "mrv_panel.csv.gz", low_memory=False)
    p = p[p.fueleu_candidate & ~p.data_issue]
    p = p[p.energy_scope_MJ > 0].copy()
    scope_fuel = p.fuel_t * p.scope_share
    p = p[scope_fuel >= MIN_SCOPE_FUEL_T].copy()
    p["lnE"] = np.log(p.energy_scope_MJ)
    p["type"] = p.groupby("imo").ship_type.transform(lambda s: s.mode().iat[0])
    return p


def two_way_fe(y, ship, cell, iters=200, tol=1e-10):
    """y = a_ship + d_cell + resid, by alternating projections. Returns (a, d, resid)."""
    a = pd.Series(0.0, index=y.index)
    d = pd.Series(0.0, index=y.index)
    for _ in range(iters):
        d_new = (y - a).groupby(cell).transform("mean")
        a_new = (y - d_new).groupby(ship).transform("mean")
        done = max((a_new - a).abs().max(), (d_new - d).abs().max()) < tol
        a, d = a_new, d_new
        if done:
            break
    return a, d, y - a - d


def robust_sd(x):
    x = pd.Series(x).dropna()
    return 1.4826 * (x - x.median()).abs().median()


def decompose(p: pd.DataFrame, drop_years=()):
    q = p[~p.year.isin(drop_years)].copy()
    q = q[q.groupby("imo").year.transform("size") >= 2]          # ship effect needs 2+ years
    cell = q.type + "_" + q.year.astype(str)
    a, d, u = two_way_fe(q.lnE, q.imo, cell)
    q["delta"], q["u"] = d, u

    # common and type parts of delta, weighted by number of ships
    cells = q.groupby(["year", "type"]).agg(delta=("delta", "first"), n=("imo", "size")).reset_index()
    eta = cells.groupby("year").apply(lambda g: np.average(g.delta, weights=g.n), include_groups=False)
    cells["eta"] = cells.year.map(eta)
    cells["tau"] = cells.delta - cells.eta

    # year-on-year changes (consecutive available years only)
    yrs = sorted(q.year.unique())
    pairs = [(y0, y1) for y0, y1 in zip(yrs[:-1], yrs[1:]) if y1 - y0 == 1]
    d_eta = pd.Series({y1: eta[y1] - eta[y0] for y0, y1 in pairs})
    tw = cells.pivot(index="type", columns="year", values="tau")
    nw = cells.pivot(index="type", columns="year", values="n")
    d_tau = pd.concat([(tw[y1] - tw[y0]).rename(y1) for y0, y1 in pairs], axis=1)
    w_tau = pd.concat([nw[y1].rename(y1) for _, y1 in pairs], axis=1)
    sd_dtau = np.sqrt(np.nansum(w_tau * d_tau ** 2) / np.nansum(w_tau.where(d_tau.notna())))

    # idiosyncratic AR(1) on consecutive years
    q = q.sort_values(["imo", "year"])
    q["u_lag"] = q.groupby("imo").u.shift()
    q["gap"] = q.year - q.groupby("imo").year.shift()
    c = q[q.gap == 1].dropna(subset=["u_lag"])
    rho = float(np.sum(c.u * c.u_lag) / np.sum(c.u_lag ** 2))
    e = c.u - rho * c.u_lag

    out = {
        "n_ship_years": len(q), "n_ships": q.imo.nunique(), "n_year_pairs": len(pairs),
        "sd_d_common": float(d_eta.std(ddof=1)) if len(d_eta) > 1 else np.nan,
        "sd_d_type": float(sd_dtau),
        "rho_idio": rho,
        "sd_e_idio": float(e.std()),
        "robust_sd_e_idio": float(robust_sd(e)),
        "sd_u_idio_level": float(q.u.std()),
    }
    tot = out["sd_d_common"] ** 2 + out["sd_d_type"] ** 2 + out["sd_e_idio"] ** 2
    for k, v in [("common", "sd_d_common"), ("type", "sd_d_type"), ("idio", "sd_e_idio")]:
        out[f"var_share_{k}"] = out[v] ** 2 / tot
    out["sd_e_by_type"] = e.groupby(c.type).agg(["size", "std"]).query("size >= 200")["std"].round(3).to_dict()
    out["e_quantiles"] = e.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(4).to_dict()
    return out, cells, q


def intensity_shocks(p: pd.DataFrame):
    """Year-on-year change in GHG intensity (g/MJ) for oil and LNG ships, and its correlation with
    the change in log energy."""
    q = p.sort_values(["imo", "year"]).copy()
    q["dg"] = q.groupby("imo").ghgie_g_per_MJ.diff()
    q["dlnE"] = q.groupby("imo").lnE.diff()
    q["gap"] = q.year - q.groupby("imo").year.shift()
    q = q[(q.gap == 1) & (q.year >= 2025)]   # 2024->2025: both years use reported CH4/N2O
    rows = {}
    for cls, grp in [("oil", q[q.fuel_class == "oil"]), ("lng", q[q.lng_mass_share > 0.5])]:
        rows[cls] = {"n": len(grp), "sd_dg": grp.dg.std(), "robust_sd_dg": robust_sd(grp.dg),
                     "corr_dg_dlnE": grp[["dg", "dlnE"]].corr().iat[0, 1]}
    return pd.DataFrame(rows).T


def attrition(p: pd.DataFrame, q: pd.DataFrame):
    """Exit rate per year and whether ships that exit next year were more volatile (survivor bias)."""
    last = p.year.max()
    s = p.sort_values(["imo", "year"]).copy()
    s["present_next"] = s.groupby("imo").year.shift(-1).eq(s.year + 1)
    ex = s[s.year < last].groupby("year").present_next.agg(lambda x: 1 - x.mean()).rename("exit_rate")
    u = q[["imo", "year", "u"]].merge(s[["imo", "year", "present_next"]], on=["imo", "year"])
    u = u[u.year < last]
    chk = pd.Series({"abs_u_stayers": u[u.present_next].u.abs().mean(),
                     "abs_u_exiting_next_year": u[~u.present_next].u.abs().mean()})
    return ex, chk


def main():
    p = load()
    base, cells, q = decompose(p)
    excl, _, _ = decompose(p, drop_years=tuple(SPECIAL_YEARS))
    rows = []
    for name, res, note in [("all_years", base, "2018-2025"),
                            ("excl_covid_redsea", excl, "drops 2020, 2021, 2024")]:
        for k, v in res.items():
            if k not in ("e_quantiles", "sd_e_by_type"):
                rows.append({"sample": name, "parameter": k, "value": v, "note": note})
        for t, v in res["sd_e_by_type"].items():
            rows.append({"sample": name, "parameter": f"sd_e_idio[{t}]", "value": v, "note": note})
        for qk, qv in res["e_quantiles"].items():
            rows.append({"sample": name, "parameter": f"e_idio_q{int(qk*100):02d}", "value": qv, "note": note})
    ints = intensity_shocks(p)
    for cls, r in ints.iterrows():
        for k, v in r.items():
            rows.append({"sample": f"intensity_{cls}", "parameter": k, "value": v, "note": "2024->2025, g/MJ"})
    params = pd.DataFrame(rows)
    params.to_csv(PROC / "shock_params.csv", index=False)
    cells.to_csv(PROC / "shock_year_effects.csv", index=False)
    ex, chk = attrition(p, q)
    pd.concat([ex, chk]).to_csv(PROC / "shock_attrition.csv", header=["value"])

    show = ["n_ships", "n_year_pairs", "sd_d_common", "sd_d_type", "rho_idio", "sd_e_idio",
            "robust_sd_e_idio", "var_share_common", "var_share_type", "var_share_idio"]
    tab = params[params.parameter.isin(show)].pivot(index="parameter", columns="sample", values="value").loc[show]
    print("Log energy-in-scope shocks:")
    print(tab.round(3).to_string(), "\n")
    print("Idiosyncratic innovation sd by ship type (all years):")
    print(pd.Series(base["sd_e_by_type"]).sort_values().to_string(), "\n")
    print("Common year effect eta_t:")
    print(cells.groupby("year").eta.first().round(3).to_string(), "\n")
    print("Intensity shocks (g CO2eq/MJ, 2024->2025):")
    print(ints.round(3).to_string(), "\n")
    print("Attrition:")
    print(pd.concat([ex, chk]).round(3).to_string())


if __name__ == "__main__":
    main()
