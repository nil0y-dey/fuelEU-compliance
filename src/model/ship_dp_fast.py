"""Compiled version of the ship problem in ship_dp.py.

FastShipDP solves the same equations as ShipDP with numba and gives the same values and the same
simulated fleet (tests/test_ship_dp_fast.py), about ten times faster. It covers the settings used for the
scenarios (pooling and borrowing as in the regulation, smoothed choices); for other settings it falls back
to ShipDP.
"""
import numpy as np
from numba import njit

from .params import G_BIO
from .ship_dp import N_MAX, ShipDP, Solution


@njit(cache=True)
def _smooth_min(a, b, c, scale):
    m = min(a, b, c)
    return m - scale * np.log(np.exp(-(a - m) / scale) + np.exp(-(b - m) / scale) + np.exp(-(c - m) / scale))


@njit(cache=True)
def _expected_cost(Q, V, t, B, A, n, par):
    """Expected cost of each renewable share for a ship in state (B, A, n) in year t, written into Q.
    V is the value function of the next year."""
    (Bg, Ag, allowed, E_nodes, E_w, g_tb, G, price, phi, fee, beta, h, theta, repay, cap, pen0, escalation,
     cumulative, scale, fixed) = par
    nB, nA = len(Bg), len(Ag)
    p, stay = price[t], beta * (1 - h)
    keep = n if cumulative else 0            # penalty count after a year without a penalty
    up = min(n + 1, N_MAX)                   # and after a year with one
    for ib in range(len(Q)):
        if not allowed[t, ib]:
            Q[ib] = np.inf
            continue
        g = g_tb[t, ib]
        pen = pen0[t] / g * (1.0 + (n / 10.0 if escalation else 0.0))
        total = 0.0
        for iq in range(len(E_nodes)):
            E = E_nodes[iq]
            bal = (G[t] - g) * E / 1e6 + B - repay * A
            value = 0.0
            for access in range(2):
                weight = (1.0 - theta) if access == 1 else theta
                if weight <= 0.0:
                    continue
                if bal >= 0:                 # surplus: sell all, or bank the best positive amount
                    sell = stay * V[0, 0, keep]
                    if access == 1:
                        sell += -p * bal + (fee if bal > 1e-9 else 0.0)
                    bank = np.inf
                    for k in range(1, nB):
                        if Bg[k] > bal:
                            break
                        c = stay * V[k, 0, keep]
                        if access == 1:
                            sold = bal - Bg[k]
                            c += -p * sold + (fee if sold > 1e-9 else 0.0)
                        bank = min(bank, c)
                    k = min(max(np.searchsorted(Bg, bal) - 1, 0), nB - 2)
                    w = min(max((bal - Bg[k]) / (Bg[k + 1] - Bg[k]), 0.0), 1.0)
                    v = (1 - w) * V[k, 0, keep] + w * V[k + 1, 0, keep]
                    if bal > Bg[-1]:
                        v += (bal - Bg[-1]) * (V[nB - 1, 0, keep] - V[nB - 2, 0, keep]) / (Bg[-1] - Bg[-2])
                    bank = min(bank, stay * v)
                    value += weight * _smooth_min(sell, bank, np.inf, scale)
                else:                        # deficit: buy, pay or borrow
                    D = -bal
                    buy = (p + phi) * D + fee + stay * V[0, 0, keep] if access == 1 else np.inf
                    pay = pen * D + stay * V[0, 0, up]
                    borrow = np.inf
                    if A <= 1e-9 and D <= cap * G[t] * E / 1e6:
                        k = min(max(np.searchsorted(Ag, D) - 1, 0), nA - 2)
                        w = min(max((D - Ag[k]) / (Ag[k + 1] - Ag[k]), 0.0), 1.0)
                        v = (1 - w) * V[0, k, keep] + w * V[0, k + 1, keep]
                        borrow = beta * ((1 - h) * v + h * repay * pen * D)
                    value += weight * _smooth_min(buy, pay, borrow, scale)
            total += (value + fixed[t, ib, iq]) * E_w[iq]
        Q[ib] = total


@njit(cache=True)
def _expected_cost_ships(V, t, B, A, n, n_shares, par):
    out = np.empty((len(B), n_shares))
    for i in range(len(B)):
        _expected_cost(out[i], V, t, B[i], A[i], n[i], par)
    return out


@njit(cache=True)
def _backward(V, b_grid, scale_b, par):
    """Backward induction; fills V[t] for t = T-1, ..., 0 and returns the best renewable shares."""
    Bg, Ag, allowed = par[0], par[1], par[2]
    T = V.shape[0] - 1
    best = np.zeros((T, len(Bg), len(Ag), N_MAX + 1))
    Q = np.empty(len(b_grid))
    for t in range(T - 1, -1, -1):
        for iB in range(len(Bg)):
            for iA in range(len(Ag)):
                for n in range(N_MAX + 1):
                    _expected_cost(Q, V[t + 1], t, Bg[iB], Ag[iA], n, par)
                    k = np.argmin(Q)
                    s = 0.0
                    for ib in range(len(b_grid)):
                        if allowed[t, ib]:
                            s += np.exp(-(Q[ib] - Q[k]) / scale_b)
                    V[t, iB, iA, n] = Q[k] - scale_b * np.log(s)
                    best[t, iB, iA, n] = b_grid[k]
    return best


class FastShipDP(ShipDP):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        ru, mk, st = self.ru, self.mk, self.st
        self.compiled = (ru.pooling and ru.all_or_nothing and ru.no_consecutive_borrow
                         and ru.borrow_cap is not None and self.lam > 0 and self.lam_bank > 0)
        if not self.compiled:
            return
        be = self.b_grid[None, :] + mk.rfnbo_floor[:, None]
        g = np.maximum((1 - be) * st.g0 + be * G_BIO, 10.0)
        allowed = self.b_grid[None, :] <= mk.b_max[:, None] + 1e-9
        fixed = np.array([[sum(self.fuel_costs(t, b, self.E_nodes)) for b in self.b_grid] for t in range(self.T)])
        inflation = 0.0 if ru.penalty_indexed else mk.inflation
        pen0 = 2400.0 * 1e6 / 41000.0 / (1 + inflation) ** (self.years - 2025.0)
        self._par = (self.B_grid, self.A_grid, allowed, self.E_nodes, self.E_w, g, self.G,
                     np.asarray(mk.pool_price, float), float(mk.phi), float(mk.pool_fee), float(mk.beta),
                     float(self.h), float(self.theta), float(ru.repay_ratio), float(ru.borrow_cap), pen0,
                     bool(ru.escalation), bool(ru.cumulative_escalation), float(self.lam_bank), fixed)

    def q_values(self, t, V_next, B, A, n):
        if not self.compiled or np.ndim(B) != 1:
            return super().q_values(t, V_next, B, A, n)
        return _expected_cost_ships(V_next, t, np.asarray(B, float), np.asarray(A, float),
                                    np.asarray(n).astype(np.int64), len(self.b_grid), self._par)

    def solve(self):
        if not self.compiled:
            return super().solve()
        V = np.zeros((self.T + 1, len(self.B_grid), len(self.A_grid), N_MAX + 1))
        V[self.T] = self.final_value()
        best = _backward(V, self.b_grid, self.lam, self._par)
        return Solution(V, best, self.B_grid, self.A_grid)
