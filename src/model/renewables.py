"""Renewable-fuel supply, 2025-2055.

Renewables are counted in bio-equivalent GJ: one unit abates as much as 1 GJ of biofuel replacing
fossil oil (0.0698 t CO2eq). Two sources:
  - biofuel, premium C_BIO * (Q / Qbar_t)^(1/eps) per GJ, eps = 2. Qbar_t (bio_reference) is the
    volume that meets the fleet's net requirement at the limit up to 2035, then grows to
    `growth` x the 2035 level by 2050 (central 2x; 1x and 3x as scenarios).
  - e-fuel (RFNBO) from 2035, at its delivered price (scenario), unlimited or with a capacity path
    beyond which its cost rises with elasticity 2. Its premium per bio-equivalent GJ
    is s + (0.0698 / r) * (P_e - P_VLSFO - s), with r = 0.0815 t/GJ abated (10 g/MJ) and s the ETS
    saving per GJ; r doubles to 2033 (RFNBO reward factor 2, Art. 5(1)).
The renewable price is the lower of the two at the margin: e-fuel caps the biofuel price.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .params import YEARS, C_BIO, TTW_CO2_FOSSIL, PROC, limits

R_BIO = 0.0698                     # t CO2eq per GJ, biofuel replacing oil
R_EFUEL = (91.5 - 10.0) / 1e3      # t CO2eq per GJ, e-fuel at 10 g/MJ replacing oil
P_VLSFO = 10.2                     # EUR/GJ (USD 474/t, 1.13 USD/EUR, 41 GJ/t; MMMC 2026)
EFUEL = {"low": (45.0, 30.0), "central": (60.0, 45.0), "high": (80.0, 70.0)}   # EUR/GJ, 2030 -> 2050
EFUEL_FROM = 2035                  # first year with e-fuel supply at scale


@dataclass
class RenewableMarket:
    q_bar: np.ndarray              # bio-equivalent GJ per year at the reference premium
    cap_mult: np.ndarray           # e-fuel premium / C_BIO (ceiling on the renewable multiplier)
    eps: float = 2.0
    scenario: str = "central"
    growth: float = 2.0
    efuel_K: np.ndarray | None = None   # bio-eq GJ of e-fuel available at the scenario price (None: unlimited)
    efuel_eps: float = 2.0             # supply elasticity beyond that capacity

    def q_supply(self, m):
        """Bio-eq GJ supplied at premium multiplier m (biofuel curve plus capacity-limited e-fuel)."""
        q = self.q_bar * m ** self.eps
        if self.efuel_K is not None:
            fin = np.isfinite(self.cap_mult)
            ratio = np.where(fin, m / np.where(fin, self.cap_mult, 1.0), 0.0)
            q = q + np.where(fin & (ratio >= 1), self.efuel_K * np.maximum(ratio, 1e-9) ** self.efuel_eps, 0.0)
        return q

    def supply_mult(self, q):
        """Renewable premium multiplier at which `q` bio-equivalent GJ are supplied."""
        return np.minimum((np.maximum(q, 1.0) / self.q_bar) ** (1 / self.eps), self.cap_mult)


def bio_reference(growth=2.0, years=YEARS):
    """Biofuel volume (GJ) supplied at the 2025 premium. Until 2035: the volume that meets the
    2025 fleet's net requirement at each year's limit, sum((g - G_t) E) / R_BIO over FuelEU ships
    in the MRV panel. After 2035: grows linearly to `growth` x the 2035 volume by 2050, then flat."""
    p = pd.read_csv(PROC / "mrv_panel.csv.gz", low_memory=False)
    p = p[(p.year == 2025) & p.fueleu_candidate & (p.energy_scope_MJ > 0)]
    req = lambda G: max(((p.ghgie_g_per_MJ - G) * p.energy_scope_MJ).sum() / 1e6, 0.0) / R_BIO
    G = limits(years)
    q = np.array([req(g) for g in G], float)
    q35 = req(limits(np.array([2035]))[0])
    after = years > 2035
    q[after] = q35 * (1 + (growth - 1) * np.minimum(years[after] - 2035, 15) / 15)
    return q


def efuel_mult(scenario="central", years=YEARS, ets_price=None, ets_share=None):
    lo, hi = EFUEL[scenario]
    pe = np.interp(years, [2030, 2050], [lo, hi])
    ets_price = np.where(years == 2025, 74.35, 80.0) if ets_price is None else ets_price
    ets_share = np.where(years == 2025, 0.70, 1.0) if ets_share is None else ets_share
    s = ets_price * ets_share * TTW_CO2_FOSSIL / 1e3
    r = np.where(years <= 2033, 2 * R_EFUEL, R_EFUEL)
    m = (s + (R_BIO / r) * (pe - P_VLSFO - s)) / C_BIO
    return np.where(years >= EFUEL_FROM, m, np.inf)


def efuel_capacity(k2050_PJ=400.0, years=YEARS):
    """Stress scenario: e-fuel for FuelEU ships grows linearly from 0 (2035) to k2050_PJ bio-eq PJ (2050),
    about half of what the 2050 limit would need on top of 2x biofuel."""
    return np.clip((years - 2035) / 15, 0, 1) * k2050_PJ * 1e6


def renewable_market(scenario="central", growth=2.0, eps=2.0, years=YEARS, efuel_K=None):
    return RenewableMarket(bio_reference(growth, years), efuel_mult(scenario, years), eps, scenario, growth, efuel_K)


def abatement_cost_per_t(mult, years=YEARS):
    """Renewable compliance cost per t CO2eq for a premium multiplier (for reporting)."""
    s = np.where(years == 2025, 74.35 * 0.7, 80.0) * TTW_CO2_FOSSIL / 1e3
    return (mult * C_BIO - s) / R_BIO
