"""Build the ship-year panel from EU MRV public files and reconstruct FuelEU pseudo-balances.

Run from the repository root:
    python src/data_process.py

Reads   data/raw/mrv/*.xlsx, data/raw/regulation/*.csv
Writes  data/processed/mrv_panel.csv.gz        one row per ship (IMO) and year, 2018-2025
        data/processed/mrv_summary_by_year.csv  fleet totals per year
        data/processed/fleet_2025_check.csv     2025 aggregates to compare with published outcomes

Method (see docs/model_spec.md when written):
1. Read the "Full" and (2024+) "Partial" emission reports; sum partial reports per ship and year.
2. FuelEU scope share = (intra-EU voyages + in-port emissions + 0.5 x voyages to/from the EU) / total,
   from the CO2 voyage split. It matches the ETS column reported from 2024.
3. Fuel mix from the CO2/fuel ratio (and CH4/fuel from 2024): LNG share by mass, oil grade by ratio.
4. Energy = fuel mass x LCV (Annex II). Tank-to-wake CO2eq from reported CO2, CH4, N2O with FuelEU GWPs
   (25, 298) from 2024; before 2024 CH4/N2O use Annex II defaults and an LNG slip estimate.
   Well-to-tank from Annex II defaults. Biofuel is not visible: if MRV reports its CO2 as zero, the
   low tank-to-wake value carries through; its well-to-tank is approximated by the oil default.
5. Pseudo compliance balance CB = (limit - intensity) x energy in scope, for the 2025 and 2030 limits.
These are reconstructions, not official balances. Because biofuel use is not visible in MRV, the
balances are best read as balances before biofuel blending (the model's abatement decision).
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

GWP_CH4, GWP_N2O = 25.0, 298.0          # FuelEU GWP100 (reproduces Annex II default intensities)
OIL = pd.DataFrame({                     # Annex II fossil oils: CO2 factor, LCV (MJ/g), WtT (g/MJ)
    "cf": [3.114, 3.151, 3.206], "lcv": [0.0405, 0.0410, 0.0427], "wtt": [13.5, 13.2, 14.4]})
LNG = {"cf": 2.750, "lcv": 0.0491, "wtt": 18.5, "n2o": 0.00011}
OIL_CH4, OIL_N2O = 0.00005, 0.00018      # g/g fuel, Annex II
LNG_CH4_KG_PER_T = 1.0                   # CH4 per tonne fuel above which a ship is treated as an LNG user
SLIP_DEFAULT = 0.017                     # LNG slip share of LNG mass if no ship-specific estimate (Otto slow speed)

COLS = {
    "imo": "IMO Number", "name": "Name", "ship_type": "Ship type", "company_imo": "IMO Number.1",
    "fuel_t": "Total fuel consumption [m tonnes]",
    "co2_t": "Total CO₂ emissions [m tonnes]",
    "co2_intra_t": "CO₂ emissions from all voyages between ports under a MS jurisdiction [m tonnes]",
    "co2_dep_t": "CO₂ emissions from all voyages which departed from ports under a MS jurisdiction [m tonnes]",
    "co2_arr_t": "CO₂ emissions from all voyages to ports under a MS jurisdiction [m tonnes]",
    "co2_berth_t": "CO₂ emissions which occurred within ports under a MS jurisdiction at berth [m tonnes]",
    "co2_port_t": "CO₂ emissions which occurred within ports under a MS jurisdiction [m tonnes]",
    "co2_ets_t": "CO2 emissions to be reported under Directive 2003/87/EC [m tonnes]",
    "ch4_t": "Total CH₄ emissions [m tonnes]",
    "n2o_t": "Total N₂O emissions [m tonnes]",
}
SUM_COLS = [c for c in COLS if c.endswith("_t")]


def read_year(path: Path) -> pd.DataFrame:
    year = int(path.name[:4])
    book = pd.ExcelFile(path)
    frames, present = [], set()
    for sheet in book.sheet_names:
        d = pd.read_excel(book, sheet_name=sheet, header=2)
        keep = {k: v for k, v in COLS.items() if v in d.columns}
        present |= set(keep)
        d = d[list(keep.values())].rename(columns={v: k for k, v in keep.items()})
        d["partial"] = "Partial" in sheet
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["imo"] = pd.to_numeric(d["imo"], errors="coerce")
    d = d.dropna(subset=["imo"])
    d["imo"] = d["imo"].astype(int)
    for c in SUM_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    agg = {c: "sum" for c in SUM_COLS}
    agg.update(name="first", ship_type="first", partial="max")
    if "company_imo" in d:
        agg["company_imo"] = "first"
    g = d.groupby("imo").agg(agg)
    g["n_reports"] = d.groupby("imo").size()
    for c in SUM_COLS:          # columns absent in a year stay NaN, not 0
        if c not in present:
            g[c] = np.nan
    g["year"] = year
    return g.reset_index()


def oil_props(ratio: pd.Series) -> pd.DataFrame:
    """LCV and WtT of the oil part, interpolated on the CO2/fuel ratio between HFO, LFO and MGO."""
    r = ratio.clip(OIL.cf.min(), OIL.cf.max())
    return pd.DataFrame({"lcv": np.interp(r, OIL.cf, OIL.lcv), "wtt": np.interp(r, OIL.cf, OIL.wtt)},
                        index=ratio.index)


def build_panel() -> pd.DataFrame:
    files = sorted((RAW / "mrv").glob("*EU_MRV_Publication_of_information.xlsx"))
    p = pd.concat([read_year(f) for f in files], ignore_index=True)
    p = p[(p.fuel_t > 0) & (p.co2_t > 0)].copy()

    # 1. FuelEU / ETS geographic scope
    port = p.co2_port_t.where(p.co2_port_t.notna() & (p.year >= 2024), p.co2_berth_t)
    scope_co2 = p.co2_intra_t.fillna(0) + port.fillna(0) + 0.5 * (p.co2_dep_t.fillna(0) + p.co2_arr_t.fillna(0))
    p["scope_share"] = (scope_co2 / p.co2_t).clip(0, 1)

    # 2. Fuel mix
    p["co2_per_fuel"] = p.co2_t / p.fuel_t
    p["ch4_kg_per_t"] = 1000 * p.ch4_t / p.fuel_t
    has_ghg = p.year >= 2024
    lng_user = np.where(has_ghg, p.ch4_kg_per_t > LNG_CH4_KG_PER_T, p.co2_per_fuel < 3.10)
    r_oil_ref = OIL.cf[1]  # LFO as the oil part of dual-fuel ships
    s = ((r_oil_ref - p.co2_per_fuel) / (r_oil_ref - LNG["cf"])).clip(0, 1)
    p["lng_mass_share"] = np.where(lng_user, s, 0.0)
    p["fuel_class"] = np.select(
        [p.lng_mass_share > 0.5, p.lng_mass_share > 0, p.co2_per_fuel < OIL.cf.min() - 0.01],
        ["lng", "lng_oil_mix", "oil_low_ratio"], default="oil")
    oil = oil_props(p.co2_per_fuel.where(p.lng_mass_share == 0, r_oil_ref))

    # 3. Energy (MJ) and well-to-tank (g CO2eq)
    g = p.fuel_t * 1e6
    s = p.lng_mass_share
    p["energy_MJ"] = g * ((1 - s) * oil.lcv + s * LNG["lcv"])
    wtt_g = g * ((1 - s) * oil.lcv * oil.wtt + s * LNG["lcv"] * LNG["wtt"])

    # 4. Tank-to-wake (g CO2eq): reported gases from 2024, defaults before
    slip_obs = (p.ch4_t / (p.fuel_t * s)).where(has_ghg & (s > 0.05))
    ship_slip = slip_obs.groupby(p.imo).median()
    fleet_slip = float(slip_obs.median()) if slip_obs.notna().any() else SLIP_DEFAULT
    slip = p.imo.map(ship_slip).fillna(fleet_slip)
    ch4_est = g * ((1 - s) * OIL_CH4 + s * slip)
    n2o_est = g * ((1 - s) * OIL_N2O + s * LNG["n2o"])
    ch4_g = np.where(has_ghg, p.ch4_t * 1e6, ch4_est)
    n2o_g = np.where(has_ghg, p.n2o_t * 1e6, n2o_est)
    ttw_g = p.co2_t * 1e6 + GWP_CH4 * ch4_g + GWP_N2O * n2o_g
    p["ghg_source"] = np.where(has_ghg, "reported", "default")
    p["lng_slip_used"] = np.where(s > 0, np.where(has_ghg, p.ch4_t / (p.fuel_t * s).replace(0, np.nan), slip), np.nan)

    # 5. Intensity and pseudo compliance balance (in scope)
    p["ghgie_g_per_MJ"] = (wtt_g + ttw_g) / p.energy_MJ
    p["energy_scope_MJ"] = p.energy_MJ * p.scope_share
    lim = pd.read_csv(RAW / "regulation" / "fueleu_limits.csv").set_index("from_year").limit_gCO2eq_per_MJ
    for yr in (2025, 2030):
        p[f"cb_{yr}_tCO2eq"] = (lim[yr] - p.ghgie_g_per_MJ) * p.energy_scope_MJ / 1e6

    # 6. Coverage flags (FuelEU: ships >= 5000 GT, cargo and passenger; MRV 2025 adds small ships)
    seen_before = p[p.year < 2025].imo.unique()
    p["offshore"] = p.ship_type.str.contains("Offshore", case=False, na=False)
    p["new_in_2025"] = (p.year == 2025) & ~p.imo.isin(seen_before)
    p["gt_uncertain"] = p.new_in_2025 & p.ship_type.eq("General cargo ship")
    p["data_issue"] = ~p.co2_per_fuel.between(1.0, 3.25) | (p.scope_share <= 0)
    p["fueleu_candidate"] = ~p.offshore & ~p.gt_uncertain & ~p.data_issue
    cols = ["imo", "year", "name", "ship_type", "company_imo", "n_reports", "partial", "fuel_t", "co2_t",
            "ch4_t", "n2o_t", "scope_share", "co2_per_fuel", "ch4_kg_per_t", "fuel_class", "lng_mass_share",
            "lng_slip_used", "ghg_source", "energy_MJ", "energy_scope_MJ", "ghgie_g_per_MJ",
            "cb_2025_tCO2eq", "cb_2030_tCO2eq", "offshore", "new_in_2025", "gt_uncertain", "data_issue", "fueleu_candidate"]
    return p[[c for c in cols if c in p]].sort_values(["imo", "year"]).reset_index(drop=True)


def summaries(p: pd.DataFrame):
    by_year = p.groupby("year").agg(
        ships=("imo", "nunique"), fuel_Mt=("fuel_t", lambda x: x.sum() / 1e6),
        energy_scope_PJ=("energy_scope_MJ", lambda x: x.sum() / 1e9),
        mean_scope_share=("scope_share", "mean"),
        lng_ships=("lng_mass_share", lambda x: int((x > 0.5).sum())),
        median_ghgie=("ghgie_g_per_MJ", "median")).round(3)

    q = p[(p.year == 2025) & p.fueleu_candidate & (p.energy_scope_MJ > 0)]
    cb = q.cb_2025_tCO2eq
    vlsfo = 91.39  # Annex II LFO well-to-wake intensity, g/MJ
    lim25 = 89.3368
    check = pd.Series({
        "ships": len(q),
        "share_ships_in_surplus": (cb > 0).mean(),
        "total_surplus_MtCO2eq": cb[cb > 0].sum() / 1e6,
        "total_deficit_MtCO2eq": -cb[cb < 0].sum() / 1e6,
        "net_balance_MtCO2eq": cb.sum() / 1e6,
        "required_reduction_if_all_vlsfo_MtCO2eq": (vlsfo - lim25) * q.energy_scope_MJ.sum() / 1e12,
        "published_required_reduction_MtCO2eq": 3.22,
        "lng_ships": int((q.lng_mass_share > 0.5).sum()),
        "share_ships_ratio_below_oil": (q.fuel_class == "oil_low_ratio").mean(),
    }).round(4)
    return by_year, check


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = build_panel()
    p.to_csv(OUT / "mrv_panel.csv.gz", index=False)
    by_year, check = summaries(p)
    by_year.to_csv(OUT / "mrv_summary_by_year.csv")
    check.to_csv(OUT / "fleet_2025_check.csv", header=["value"])
    print(f"Panel: {len(p):,} ship-years, {p.imo.nunique():,} ships -> data/processed/mrv_panel.csv.gz\n")
    print(by_year.to_string(), "\n")
    print("2025 check (FuelEU candidates):")
    print(check.to_string())


if __name__ == "__main__":
    main()
