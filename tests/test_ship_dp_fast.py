"""The compiled ship problem gives the same values and the same simulated fleet as ship_dp.py."""
from dataclasses import replace

import numpy as np
import pytest

import src.model.market as M
from src.model.params import FUELEU, YEARS, Market
from src.model.ship_dp import ShipDP
from src.model.ship_dp_fast import FastShipDP

RULES = {"FuelEU": FUELEU, "no escalation": replace(FUELEU, escalation=False),
         "cumulative": replace(FUELEU, cumulative_escalation=True), "indexed": replace(FUELEU, penalty_indexed=True)}


@pytest.mark.parametrize("rules", RULES.values(), ids=RULES.keys())
def test_same_as_reference(rules):
    late = YEARS >= 2040
    market = Market(pool_price=np.where(late, 400.0, 200.0), ren_mult=np.where(late, 1.6, 1.0),
                    rfnbo_floor=np.where(YEARS >= 2034, 0.023, 0.0), rfnbo_premium=np.full(len(YEARS), 30.0))
    ship = M.fleet_classes(market)[3][0]
    settings = dict(logit_b=0.02, logit_bank=0.05, **M.GRID)
    ref, fast = ShipDP(ship, market, rules, **settings), FastShipDP(ship, market, rules, **settings)
    assert fast.compiled
    ref_solution, fast_solution = ref.solve(), fast.solve()
    assert np.allclose(ref_solution.V, fast_solution.V, rtol=1e-9)
    assert np.array_equal(ref_solution.b_star, fast_solution.b_star)
    a, b = ref.simulate(ref_solution, n_ships=200), fast.simulate(fast_solution, n_ships=200)
    assert np.allclose(a.to_numpy(), b.to_numpy(), rtol=1e-7)
