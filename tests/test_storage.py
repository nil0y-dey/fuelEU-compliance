"""Checks of the competitive-storage banking model (src/model/storage_market.py)."""
import numpy as np
import pytest

from src.model.storage_market import Storage, inputs, rule_sets
from src.model.bio_shock import BioShock


@pytest.fixture(scope="module")
def inp():
    return inputs()


def test_no_shock_reproduces_ship_level_prices(inp):
    """Without a shock, FuelEU rules give the calibrated ship-level price path (2027 on: 2025-26
    differ because unpooled ships borrow, which moves the price once supply slopes up)."""
    st = Storage(inp, BioShock(sigma=0.0), rule_sets()["R5"]).solve()
    o = st.simulate(n=200)
    p = o["price"].mean(0)
    assert np.allclose(p[2:], inp.p_ref[2:], rtol=0.005)
    assert o["bank"].max() < 1.0


def test_transferable_bank_never_costs_more(inp):
    """Removing the bank loss only relaxes a constraint, so expected cost cannot rise."""
    sh = BioShock(sigma=0.45)
    r = rule_sets()
    pi = sh.chain()[2]
    s5, s5t = Storage(inp, sh, r["R5"]).solve(), Storage(inp, sh, r["R5T"]).solve()
    c5 = pi @ np.array([np.interp(0.0, s5.grid, v) for v in s5.V0])
    c5t = pi @ np.array([np.interp(0.0, s5t.grid, v) for v in s5t.V0])
    assert c5t <= c5 + 1e-6


def test_banking_rises_with_volatility(inp):
    r = rule_sets()["R5T"]
    banks = [Storage(inp, BioShock(sigma=s), r).solve().simulate(n=2000)["bank"].mean() for s in (0.15, 0.45)]
    assert banks[1] > banks[0]
