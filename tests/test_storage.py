"""Checks of the fleet storage layer (src/model/storage_market.py). They need the layer-1 base
equilibrium, results/fleet_base_central.csv, and are skipped without it."""
import numpy as np
import pytest

from src.model.bio_shock import BioShock
from src.model.storage_market import RESULTS, Storage, fleet_hazard, inputs, rule_sets

pytestmark = pytest.mark.skipif(not (RESULTS / "fleet_base_central.csv").exists(),
                                reason="needs results/fleet_base_central.csv")


@pytest.fixture(scope="module")
def inp():
    return inputs()


@pytest.fixture(scope="module")
def h():
    return fleet_hazard()


def test_no_shock_reproduces_layer1_prices(inp, h):
    """Without a shock, the ship-bound bank reproduces the layer-1 price path in every year
    without borrowing (borrowing by unpooled ships moves the price once supply slopes up)."""
    o = Storage(inp, BioShock(sigma=0.0), rule_sets(h)["ship_bound"]).solve().simulate(n=200)
    free = (o["borrow"].mean(0) < 1.0) & np.r_[True, o["borrow"].mean(0)[:-1] < 1.0]
    assert np.allclose(o["price"].mean(0)[free], inp.p_ref[free], rtol=0.01)


def test_transferable_bank_never_costs_more(inp, h):
    """Removing the bank decay only relaxes a constraint, so expected cost cannot rise."""
    sh = BioShock(sigma=0.45)
    r = rule_sets(h)
    pi = sh.chain()[2]
    s5, s5t = Storage(inp, sh, r["ship_bound"]).solve(), Storage(inp, sh, r["transferable"]).solve()
    c5 = pi @ np.array([np.interp(0.0, s5.grid, v) for v in s5.V0])
    c5t = pi @ np.array([np.interp(0.0, s5t.grid, v) for v in s5t.V0])
    assert c5t <= c5 + 1e-6


def test_banking_rises_with_volatility(inp, h):
    r = rule_sets(h)["transferable"]
    banks = [Storage(inp, BioShock(sigma=s), r).solve().simulate(n=2000)["bank"].mean() for s in (0.15, 0.45)]
    assert banks[1] > banks[0]
