"""Parameters for the FuelEU compliance model (docs/model_spec.md, sections 2, 3, 6, 7).

Regulatory values come from data/raw/regulation; ship types and shocks from data/processed
(run src/data_process.py and src/calibrate_shocks.py first).
"""
from dataclasses import dataclass, field, replace
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

YEARS = np.arange(2025, 2040)                       # 2025..2039


def limits(years=YEARS) -> np.ndarray:
    """GHG intensity limit G_t (g/MJ), Art. 4(2)."""
    lim = pd.read_csv(RAW / "regulation" / "fueleu_limits.csv").set_index("from_year").limit_gCO2eq_per_MJ
    starts = np.array(lim.index)
    return np.array([lim[starts[starts <= y].max()] for y in years])


def penalty_per_t(g, n_prev):
    """EUR per tCO2eq of remaining deficit: Annex IV(B)(a) x (1 + n/10), Art. 23(2).
    g: actual intensity (g/MJ); n_prev: consecutive penalised periods before this one."""
    return 2400.0 * 1e6 / (41000.0 * np.asarray(g)) * (1.0 + np.asarray(n_prev) / 10.0)


@dataclass
class Market:
    """Prices faced by ships (exogenous until the market module closes the model)."""
    pool_price: np.ndarray = field(default_factory=lambda: np.full(len(YEARS), 208.0))  # EUR/tCO2eq
    phi: float = 20.0                  # buyer's intermediation spread, EUR/t (assumed; sensitivity)
    pool_fee: float = 2300.0           # fixed cost per ship and year of joining a pool, EUR (calibrated: 92% pool share)
    ets_price: np.ndarray = field(default_factory=lambda: np.where(YEARS == 2025, 74.35, 80.0))  # EUR/tCO2
    ets_share: np.ndarray = field(default_factory=lambda: np.where(YEARS == 2025, 0.70, 1.0))
    beta: float = 1 / 1.08             # 8% discount rate
    exit_hazard: float = 0.25          # P(ship leaves EU scope next year)


@dataclass
class Rules:
    """Switches for the rule experiments R0-R5 (model_spec section 10)."""
    borrow_cap: float | None = 0.02    # share of limit x energy; None = no cap
    all_or_nothing: bool = True        # borrowing covers the whole deficit or nothing
    repay_ratio: float = 1.1
    no_consecutive_borrow: bool = True
    exit_loses_bank: bool = True       # surplus bound to the ship
    escalation: bool = True
    pooling: bool = True                       # False: no pools (each ship complies alone)
    price_linked_penalty: float | None = None   # if set: penalty = this multiple of the year's pool
                                                # price (CCTS 2x, Korea 3x), no escalation


FUELEU = Rules()
# Rule ladder (model_spec section 10). "No borrowing in a pool year" is built into every variant:
# a ship either borrows or buys in a pool for a given deficit.
R0_FREE = Rules(borrow_cap=0.02, all_or_nothing=False, repay_ratio=1.0,
                no_consecutive_borrow=False, exit_loses_bank=False, escalation=False)
R1_SHIPBOUND = replace(R0_FREE, exit_loses_bank=True)
R2_CAP = replace(R1_SHIPBOUND, all_or_nothing=True)
R3_REPAY = replace(R2_CAP, repay_ratio=1.1, no_consecutive_borrow=True)
R5_FUELEU = FUELEU

# Biofuel (model_spec section 6): from MMMC 2025 B30 figures, USD/EUR 1.13
G_BIO = 21.7          # g/MJ well-to-wake of the bio component
C_BIO = 22.4          # EUR per GJ of biofuel, premium over VLSFO
B_GRID = np.round(np.arange(0.0, 0.301, 0.05), 2)   # biofuel energy share choices (up to B30)
TTW_CO2_FOSSIL = 76.85                               # g CO2/MJ tank-to-wake, LFO (3.151 / 0.041)
TTW_CO2_LNG = 56.0                                   # g CO2/MJ tank-to-wake, LNG (2.750 / 0.0491)


@dataclass
class ShipType:
    name: str
    n_ships: int
    E_median_MJ: float       # median scope energy
    g0: float                # intensity before biofuel, g/MJ
    sigma_e: float           # sd of log energy shock
    c_bio: float = C_BIO     # EUR/GJ biofuel premium for this type
    ttw_co2: float = TTW_CO2_FOSSIL   # g fossil CO2/MJ tank-to-wake (ETS base); LNG ~56
    exit_hazard: float | None = None  # P(leave EU scope next year); None = Market default
    g0_quantiles: tuple = ()          # within-type intensity distribution (101 quantiles, 0..100%)


GROUPS = {
    "Container ship": "container", "Ro-pax ship": "ropax_roro", "Ro-ro ship": "ropax_roro",
    "Vehicle carrier": "ropax_roro", "Container/ro-ro cargo ship": "ropax_roro",
    "Oil tanker": "tanker", "Chemical tanker": "tanker",
    "Passenger ship": "passenger", "Passenger ship (Cruise Passenger ship)": "passenger",
}
LNG_SPLIT = 85.0      # g/MJ: below = low-slip LNG (keeps surplus after 2030), above = high-slip


def ship_types(year=2025) -> list[ShipType]:
    """14 representative types: 5 oil groups + 2 LNG groups, each split at its median energy."""
    p = pd.read_csv(PROC / "mrv_panel.csv.gz", low_memory=False)
    p = p[(p.year == year) & p.fueleu_candidate & (p.energy_scope_MJ > 0)].copy()
    lng = p.lng_mass_share > 0.5
    p["group"] = np.where(lng, np.where(p.ghgie_g_per_MJ < LNG_SPLIT, "lng_low", "lng_high"),
                          p.ship_type.map(GROUPS).fillna("bulk_other"))
    # exit hazard by group: share of ships in year t (2018-2024) not in the data in t+1
    allp = pd.read_csv(PROC / "mrv_panel.csv.gz", low_memory=False)
    allp = allp[allp.fueleu_candidate & (allp.energy_scope_MJ > 0)].sort_values(["imo", "year"])
    lng_a = allp.lng_mass_share > 0.5
    allp["group"] = np.where(lng_a, np.where(allp.ghgie_g_per_MJ < LNG_SPLIT, "lng_low", "lng_high"),
                             allp.ship_type.map(GROUPS).fillna("bulk_other"))
    allp["stay"] = allp.groupby("imo").year.shift(-1).eq(allp.year + 1)
    hazard = (1 - allp[allp.year < allp.year.max()].groupby("group").stay.mean()).to_dict()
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
