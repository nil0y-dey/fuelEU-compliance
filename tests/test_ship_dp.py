"""Hand-checked tests for the FuelEU rules in the ship model. Run: python -m pytest -q tests"""
import numpy as np
import pytest
from src.model.params import ShipType, Market, Rules, penalty_per_t, limits, YEARS
from src.model.ship_dp import ShipDP, BANK_SELL, BUY, PAY, BORROW


def make_dp(rules=None, price=208.0, g0=91.5, hazard=0.25):
    st = ShipType("test", 1, 100e6, g0, 0.01)                 # 100 TJ, almost no uncertainty
    mk = Market(pool_price=np.full(len(YEARS), price), phi=20.0, pool_fee=3000.0, exit_hazard=hazard)
    return ShipDP(st, mk, rules or Rules())


def zero_V(dp):
    return np.zeros((len(dp.B_grid), len(dp.A_grid), 4))


def test_penalty_and_escalation():
    assert penalty_per_t(91.16, 0) == pytest.approx(642.2, abs=0.1)        # Annex IV(B)
    assert penalty_per_t(91.16, 2) == pytest.approx(642.2 * 1.2, abs=0.1)  # Art. 23(2), n = 3rd year


def test_limits():
    G = dict(zip(YEARS, limits()))
    assert G[2025] == pytest.approx(89.3368) and G[2030] == pytest.approx(85.6904)
    assert G[2035] == pytest.approx(77.9418)


def test_buy_cost_in_pool():
    dp = make_dp(Rules(borrow_cap=0.0))                       # borrowing impossible
    E = 100e6
    D = (91.5 - dp.G[0]) * E / 1e6                            # deficit in tonnes
    c, act, *_ = dp.stage(0, zero_V(dp), 0.0, 0.0, 0, 0.0, E)
    assert act == BUY
    assert c == pytest.approx((208 + 20) * D + 3000)


def test_borrow_eligibility():
    dp = make_dp(g0=90.8)                                     # deficit 1.46 g/MJ < 2% cap (1.79)
    E = 100e6
    _, act, _, An, _ = dp.stage(0, zero_V(dp), 0.0, 0.0, 0, 0.0, E)
    assert act == BORROW and An == pytest.approx((90.8 - dp.G[0]) * E / 1e6)
    _, act2, *_ = dp.stage(0, zero_V(dp), 0.0, 10.0, 0, 0.0, E)   # borrowed last year
    assert act2 != BORROW                                      # Art. 20(2)(b)
    dp3 = make_dp(g0=91.5)                                     # deficit 2.16 > cap 1.79
    _, act3, *_ = dp3.stage(0, zero_V(dp3), 0.0, 0.0, 0, 0.0, E)
    assert act3 != BORROW                                      # all-or-nothing cap, Art. 20(2)(a)


def test_partial_borrow_when_allowed():
    # no exit risk: borrowing 1.79 g/MJ and paying the penalty on the rest beats buying all
    dp = make_dp(Rules(all_or_nothing=False), g0=91.5, hazard=0.0)
    _, act, _, An, _ = dp.stage(0, zero_V(dp), 0.0, 0.0, 0, 0.0, 100e6)
    assert act == BORROW and An == pytest.approx(0.02 * dp.G[0] * 100)


def test_surplus_sold_when_bank_worthless():
    dp = make_dp(g0=84.0)
    c, act, Bn, *_ = dp.stage(0, zero_V(dp), 0.0, 0.0, 0, 0.0, 100e6)
    S = (dp.G[0] - 84.0) * 100
    assert act == BANK_SELL and Bn == 0.0
    assert c == pytest.approx(-208 * S + 3000)


def test_penalty_chosen_when_pool_too_expensive():
    dp = make_dp(Rules(borrow_cap=0.0), price=700.0)
    _, act, _, _, nn = dp.stage(0, zero_V(dp), 0.0, 0.0, 0, 0.0, 100e6)
    assert act == PAY and nn == 1


def test_repayment_reduces_balance():
    dp = make_dp(Rules(borrow_cap=0.0), g0=89.3368)   # balance exactly zero before repayment
    E = 100e6
    c, act, *_ = dp.stage(0, zero_V(dp), 0.0, 10.0, 0, 0.0, E)
    assert act == BUY and c == pytest.approx(228 * 11.0 + 3000, rel=1e-6)   # 1.1 x 10 t repaid


@pytest.mark.parametrize("smooth", [0.0, 0.05])
def test_no_banking_at_flat_prices(smooth):
    """At a flat pool price, banking loses value (discounting + exit risk): ships must not bank.
    Guards against smoothing creating spurious banking."""
    st = ShipType("lng_like", 1, 4e8, 80.0, 0.48, exit_hazard=0.15)
    mk = Market(pool_price=np.full(len(YEARS), 150.0), access_loss=0.0)   # with no access, banking is the only use of surplus
    dp = ShipDP(st, mk, nB=18, nA=10, nq=7, logit_b=0.02, logit_bank=smooth)
    sim = dp.simulate(dp.solve(), n_ships=1000).set_index("year")
    banked_share = sim.mean_bank_t / (sim.mean_bank_t + sim.sold_t)
    assert banked_share.loc[2026:2038].max() < 0.02


def test_banking_before_limit_step():
    """With a price that jumps at the 2030 limit step and no exit risk, ships bank in 2029."""
    st = ShipType("lng_like", 1, 4e8, 80.0, 0.48, exit_hazard=0.0)
    price = np.where(YEARS < 2030, 150.0, 300.0)
    dp = ShipDP(st, Market(pool_price=price), nB=18, nA=10, nq=7)
    sim = dp.simulate(dp.solve(), n_ships=1000).set_index("year")
    assert sim.mean_bank_t.loc[2029] > 0.5 * (sim.mean_bank_t.loc[2029] + sim.sold_t.loc[2029])
