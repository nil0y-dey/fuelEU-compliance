"""Parameters of the FuelEU compliance model.

Regulatory values come from data/raw/regulation; ship types, energy shocks and exit hazards from
data/processed (run src/data_process.py and src/calibrate_shocks.py first).
Monetary values are in real 2025 euros.
"""
from dataclasses import dataclass, field
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

# Model horizon. Years after 2050 are run-out years that keep the end of the horizon away from the
# reported years; FUELEU_HORIZON_END=2060 extends them for the horizon check.
HORIZON_END = int(os.environ.get("FUELEU_HORIZON_END", "2055"))
YEARS = np.arange(2025, HORIZON_END + 1)
REPORT_END = 2050                  # last reported year


def limits(years=YEARS) -> np.ndarray:
    """GHG intensity limit G_t (g CO2eq/MJ), Art. 4(2)."""
    lim = pd.read_csv(RAW / "regulation" / "fueleu_limits.csv").set_index("from_year").limit_gCO2eq_per_MJ
    starts = np.array(lim.index)
    return np.array([lim[starts[starts <= y].max()] for y in years])


def penalty_per_t(g, n_prev):
    """Nominal EUR per t CO2eq of remaining deficit, Annex IV Part B, with the escalation factor of
    Art. 23(2). g: the ship's actual intensity (g/MJ); n_prev: consecutive penalty periods before
    this one."""
    return 2400.0 * 1e6 / (41000.0 * np.asarray(g)) * (1.0 + np.asarray(n_prev) / 10.0)


def b_max_path(reach=2050):
    """Technical cap on a ship's renewable share (biofuel-equivalent units): 0.30 until 2034, rising
    linearly to 1.17 (100% e-fuel) in the year `reach`."""
    return np.clip(0.30 + 0.87 * (YEARS - 2034) / (reach - 2034), 0.30, 1.17)


def ets_price_path(price_2050=80.0):
    """EU ETS allowance price in 2025 euros: the 2025 average, then a straight line from 80 in 2026 to
    `price_2050` in 2050, constant after."""
    return np.where(YEARS == 2025, 74.35, np.interp(YEARS, [2026, 2050], [80.0, price_2050]))


@dataclass
class Market:
    """Prices and market settings faced by ships."""
    pool_price: np.ndarray = field(default_factory=lambda: np.full(len(YEARS), 208.0))  # EUR/t CO2eq
    ren_mult: np.ndarray = field(default_factory=lambda: np.ones(len(YEARS)))  # renewable premium / C_BIO
    efuel_mult: np.ndarray | None = None    # e-fuel premium / C_BIO; set only for separate fuel markets (see
                                            # ShipDP.fuel_costs)
    phi: float = 20.0                  # margin a buyer pays on top of the pool price, EUR/t
    pool_fee: float = 100.0            # EUR per ship-year in a pool (calibrated)
    access_loss: float = 0.075         # yearly probability of no pool access (calibrated)
    access_persistent: bool = False    # True: a fixed share access_loss of ships never has pool access
    ets_price: np.ndarray = field(default_factory=ets_price_path)      # EUR/t CO2
    ets_share: np.ndarray = field(default_factory=lambda: np.where(YEARS == 2025, 0.70, 1.0))
    beta: float = 1 / 1.08             # real discount factor
    exit_hazard: float = 0.25          # default probability of leaving EU trade (types carry their own)
    inflation: float = 0.02            # erodes the nominal penalty in real terms unless indexed
    b_max: np.ndarray = field(default_factory=b_max_path)
    rfnbo_floor: np.ndarray = field(default_factory=lambda: np.zeros(len(YEARS)))    # forced RFNBO share
    rfnbo_premium: np.ndarray = field(default_factory=lambda: np.zeros(len(YEARS)))  # EUR per biofuel-eq. GJ


@dataclass(frozen=True)
class Rules:
    """FuelEU flexibility and penalty rules, with switches for counterfactuals."""
    borrow_cap: float | None = 0.02          # share of limit x energy (Art. 20(2)); None = no cap
    all_or_nothing: bool = True              # borrowing covers the whole deficit or nothing
    repay_ratio: float = 1.1                 # Art. 20(2)
    no_consecutive_borrow: bool = True       # Art. 20(3)
    escalation: bool = True                  # Art. 23(2)
    cumulative_escalation: bool = False      # counterfactual: penalty years counted without reset
    penalty_indexed: bool = False            # counterfactual: penalty constant in real terms
    pooling: bool = True                     # Art. 21


FUELEU = Rules()

G_BIO = 21.7          # g CO2eq/MJ well-to-wake of the biofuel component
C_BIO = 22.4          # EUR per GJ, biofuel premium over VLSFO in 2025
# Renewable shares a ship can choose, in biofuel-equivalent units; 1.17 = 100% e-fuel (81.5 / 69.8 g/MJ abated)
B_GRID = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.85, 0.90, 0.95, 1.0, 1.17])
B_GRID_12 = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0, 1.17])   # numerical check
TTW_CO2_FOSSIL = 76.85    # g CO2/MJ tank-to-wake, fuel oil (3.151 / 0.041)
TTW_CO2_LNG = 56.0        # g CO2/MJ tank-to-wake, LNG (2.750 / 0.0491)


@dataclass
class ShipType:
    name: str
    n_ships: int
    E_median_MJ: float                     # median energy in scope
    g0: float                              # intensity before renewables, g CO2eq/MJ
    sigma_e: float                         # s.d. of the log energy shock
    c_bio: float = C_BIO                   # EUR/GJ renewable premium for this class
    ttw_co2: float = TTW_CO2_FOSSIL        # g CO2/MJ tank-to-wake (ETS base)
    exit_hazard: float | None = None       # probability of leaving EU trade; None = Market default
    g0_quantiles: tuple = ()               # within-type intensity distribution (101 quantiles)
    access_override: float | None = None   # class-specific access-loss probability


GROUPS = {
    "Container ship": "container", "Ro-pax ship": "ropax_roro", "Ro-ro ship": "ropax_roro",
    "Vehicle carrier": "ropax_roro", "Container/ro-ro cargo ship": "ropax_roro",
    "Oil tanker": "tanker", "Chemical tanker": "tanker",
    "Passenger ship": "passenger", "Passenger ship (Cruise Passenger ship)": "passenger",
}
LNG_SPLIT = 85.0      # g/MJ: below = low-slip LNG, above = high-slip LNG


def _group(df):
    lng = df.lng_mass_share > 0.5
    return np.where(lng, np.where(df.ghgie_g_per_MJ < LNG_SPLIT, "lng_low", "lng_high"),
                    df.ship_type.map(GROUPS).fillna("bulk_other"))


def ship_types(year=2025) -> list[ShipType]:
    """14 representative types: five oil groups and two LNG groups, each split at its median energy.
    Exit hazard by group: share of ships present in year t (2018-2024) and absent in t+1."""
    allp = pd.read_csv(PROC / "mrv_panel.csv.gz", low_memory=False)
    allp = allp[allp.fueleu_candidate & (allp.energy_scope_MJ > 0)].sort_values(["imo", "year"])
    allp["group"] = _group(allp)
    allp["stay"] = allp.groupby("imo").year.shift(-1).eq(allp.year + 1)
    hazard = (1 - allp[allp.year < allp.year.max()].groupby("group").stay.mean()).to_dict()
    p = allp[allp.year == year].copy()
    sh = pd.read_csv(PROC / "shock_params.csv")
    sh = sh[(sh["sample"] == "all_years") & sh.parameter.str.startswith("sd_e_idio[")]
    sd_type = dict(zip(sh.parameter.str[10:-1], sh.value))
    p["sigma"] = p.ship_type.map(sd_type).fillna(float(np.median(list(sd_type.values()))))
    out = []
    for grp, d in p.groupby("group"):
        cut = d.energy_scope_MJ.median()
        for size, s in [("small", d[d.energy_scope_MJ <= cut]), ("large", d[d.energy_scope_MJ > cut])]:
            out.append(ShipType(name=f"{grp}_{size}", n_ships=len(s),
                                E_median_MJ=float(s.energy_scope_MJ.median()),
                                g0=float(s.ghgie_g_per_MJ.median()),
                                sigma_e=float(s.sigma.mean()),
                                ttw_co2=TTW_CO2_LNG if grp.startswith("lng") else TTW_CO2_FOSSIL,
                                exit_hazard=float(hazard[grp]),
                                g0_quantiles=tuple(np.quantile(s.ghgie_g_per_MJ, np.linspace(0, 1, 101)))))
    return out


if __name__ == "__main__":
    print("Limits:", dict(zip(YEARS, limits())))
    print(f"Penalty at 91.16 g/MJ: {penalty_per_t(91.16, 0):.1f} EUR/t")
    for t in ship_types():
        print(f"{t.name:22s} n={t.n_ships:5d}  E={t.E_median_MJ/1e6:8.1f} TJ  g0={t.g0:6.2f}  "
              f"sigma={t.sigma_e:.3f}  exit={t.exit_hazard:.3f}")
