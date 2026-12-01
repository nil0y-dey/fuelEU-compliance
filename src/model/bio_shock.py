"""Common shock to the biofuel premium for the fleet storage layer.

The premium multiplier m_z, z in {low, mid, high}, follows a 3-state Markov chain (Rouwenhorst 1995)
with stationary s.d. sigma of log m and persistence rho; the mean multiplier is 1.
"""
from dataclasses import dataclass

import numpy as np

from .params import G_BIO

R_BIO = (91.5 - G_BIO) / 1e3          # t CO2eq abated per GJ of biofuel replacing fuel oil (0.0698)


@dataclass
class BioShock:
    sigma: float = 0.45               # stationary s.d. of the log premium multiplier
    rho: float = 0.6                  # year-to-year persistence

    def chain(self):
        """Multipliers m, transition matrix P and stationary distribution pi."""
        p = (1 + self.rho) / 2
        P = np.array([[p * p, 2 * p * (1 - p), (1 - p) ** 2],
                      [p * (1 - p), p * p + (1 - p) ** 2, p * (1 - p)],
                      [(1 - p) ** 2, 2 * p * (1 - p), p * p]])
        x = np.array([-1.0, 0.0, 1.0]) * np.sqrt(2) * self.sigma
        pi = np.array([0.25, 0.5, 0.25])
        m = np.exp(x) / (pi @ np.exp(x))
        return m, P, pi
