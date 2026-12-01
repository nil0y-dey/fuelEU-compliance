"""Common biofuel-price shock (robustness for the 'banking is irrelevant' result, spec section 16).

All ships face the same biofuel premium multiplier m_z, z in {low, mid, high}, following a
3-state Markov chain (Rouwenhorst) with stationary sd sigma of log m and persistence rho.
The pool price moves with the marginal biofuel cost (in the calibrated equilibrium the price is
pinned by it): if c is the net biofuel cost per GJ at the margin, p_z = (m_z c_gross - s_ets) / r,
with r = 0.0698 t/GJ abatement per GJ of biofuel and s_ets the ETS saving per GJ.

This is a partial-equilibrium test: prices follow the shock but do not respond to banking, so it
overstates how much banking can smooth prices - an upper bound on the value of banking.
"""
from dataclasses import dataclass
import numpy as np

from .params import G_BIO, TTW_CO2_FOSSIL, Market, Rules, ShipType, B_GRID
from .ship_dp import ShipDP, Solution, N_MAX

R_BIO = (91.5 - G_BIO) / 1e3          # tCO2eq abated per GJ of biofuel replacing oil (0.0698)


@dataclass
class BioShock:
    sigma: float = 0.30               # stationary sd of log premium multiplier
    rho: float = 0.6                  # year-to-year persistence

    def chain(self):
        p = (1 + self.rho) / 2
        P = np.array([[p * p, 2 * p * (1 - p), (1 - p) ** 2],
                      [p * (1 - p), p * p + (1 - p) ** 2, p * (1 - p)],
                      [(1 - p) ** 2, 2 * p * (1 - p), p * p]])
        x = np.array([-1.0, 0.0, 1.0]) * np.sqrt(2) * self.sigma
        pi = np.array([0.25, 0.5, 0.25])
        m = np.exp(x) / (pi @ np.exp(x))          # mean multiplier 1
        return m, P, pi

    def price_paths(self, p_eq, market: Market):
        """Pool price by year and state, from the deterministic equilibrium path p_eq."""
        m, _, _ = self.chain()
        s_ets = market.ets_price * market.ets_share * TTW_CO2_FOSSIL / 1e3      # EUR/GJ
        c_gross = p_eq * R_BIO + s_ets
        return np.maximum((m[None, :] * c_gross[:, None] - s_ets[:, None]) / R_BIO, 1.0)

    def path(self, T, rng):
        m, P, pi = self.chain()
        z = [rng.choice(3, p=pi)]
        for _ in range(T - 1):
            z.append(rng.choice(3, p=P[z[-1]]))
        return np.array(z)


class ShockedShipDP(ShipDP):
    def __init__(self, st: ShipType, market: Market, rules: Rules, shock: BioShock, price_z, **kw):
        super().__init__(st, market, rules, **kw)
        self.m, self.P, _ = shock.chain()
        self.price_z = np.asarray(price_z)
        self.z = 1
        self.z_path = None
        self.mu = np.ones_like(self.price_z)          # biofuel supply-curve multiplier by year, state

    def price(self, t):
        return self.price_z[t, self.z]

    def cbio(self, t):
        return self.st.c_bio * self.m[self.z] * self.mu[t, self.z]

    def solve(self) -> Solution:
        nB, nA, nZ = len(self.B_grid), len(self.A_grid), 3
        V = np.zeros((self.T + 1, nB, nA, N_MAX + 1, nZ))
        for z in range(nZ):
            pT = self.price_z[-1, z]
            V[self.T][..., z] = (-pT * self.B_grid[:, None, None]
                                 + self.ru.repay_ratio * (pT + self.mk.phi) * self.A_grid[None, :, None]
                                 + 0 * np.arange(N_MAX + 1)[None, None, :])
        b_star = np.zeros((self.T, nB, nA, N_MAX + 1, nZ))
        Bg, Ag, Ng = np.meshgrid(self.B_grid, self.A_grid, np.arange(N_MAX + 1), indexing="ij")
        for t in range(self.T - 1, -1, -1):
            EV = V[t + 1] @ self.P.T                     # EV[..., z] = sum_z' P[z, z'] V[..., z']
            for z in range(nZ):
                self.z = z
                Q = self.q_values(t, EV[..., z], Bg, Ag, Ng)
                V[t][..., z] = self.softmin(Q)
                b_star[t][..., z] = B_GRID[Q.argmin(-1)]
        return Solution(V, b_star, self.B_grid, self.A_grid)

    def on_year(self, t):
        self.z = int(self.z_path[t])

    def next_V(self, sol, t):
        return (sol.V[t + 1] @ self.P.T)[..., self.z]
