"""Single-type ship compliance problem under FuelEU (docs/model_spec.md, sections 4-8).

A ship chooses its biofuel share b before its energy use E is known, then, given its adjusted
balance, chooses to bank / sell surplus, or to borrow, buy in a pool, or pay the penalty.
The pool price path is exogenous here; src/model/market.py (later) makes it an equilibrium.

Costs are expected discounted EUR; V_t(B, A, n) is the cost-to-go of a ship at the start of year t
with banked surplus B (t), last year's borrowing A (t) and n consecutive penalised years before t.
"""
from dataclasses import dataclass
import numpy as np

from .params import (YEARS, B_GRID, G_BIO, Market, Rules, ShipType, limits, penalty_per_t)

BANK_SELL, BUY, PAY, BORROW = 0, 1, 2, 3
N_MAX = 10                    # escalation counter cap (multiplier up to 2.0)


@dataclass
class Solution:
    V: np.ndarray            # (T+1, nB, nA, nN) cost-to-go
    b_star: np.ndarray       # (T, nB, nA, nN) optimal biofuel share
    B_grid: np.ndarray
    A_grid: np.ndarray


class ShipDP:
    def __init__(self, st: ShipType, market: Market | None = None, rules: Rules | None = None,
                 years=YEARS, nB=30, nA=20, nq=9, logit_b=0.0, logit_bank=0.0):
        """Optional smoothing (EUR per GJ of the ship's median energy), for the market solver:
        logit_b: logit over the biofuel grid; logit_bank: binary logit between selling all surplus
        and banking the best amount. Binary (not over every bank amount) so that many small bank
        options cannot add up to spurious banking; tests/test_ship_dp.py checks this."""
        self.st, self.mk, self.ru = st, market or Market(), rules or Rules()
        self.lam = logit_b * st.E_median_MJ / 1e3
        self.lam_bank = logit_bank * st.E_median_MJ / 1e3
        self.theta = st.access_override if st.access_override is not None else market.access_loss
        self.h = st.exit_hazard if st.exit_hazard is not None else self.mk.exit_hazard
        self.years = np.asarray(years)
        self.T = len(self.years)
        self.G = limits(self.years)
        u = st.E_median_MJ / 1e6                           # tonnes per (g/MJ) at median energy
        self.B_grid = 8 * u * np.linspace(0, 1, nB) ** 2
        a_max = 0.02 * self.G.max() * np.exp(3.5 * st.sigma_e) * u
        self.A_grid = a_max * np.linspace(0, 1, nA) ** 2
        x, w = np.polynomial.hermite.hermgauss(nq)        # E = E_med * exp(sigma * z), z ~ N(0,1)
        self.E_nodes = st.E_median_MJ * np.exp(np.sqrt(2) * st.sigma_e * x)
        self.E_w = w / np.sqrt(np.pi)

    # ---------------------------------------------------------------- one year, after shocks
    def stage(self, t, V_next, B, A, n, b, E, rng=None, access=True):
        """Best flexibility action after E is known. Broadcasts over B, A, n, E.
        Returns (cost incl. discounted continuation, action, B', A', n')."""
        mk, ru, st = self.mk, self.ru, self.st
        G, p, beta, h = self.G[t], self.price(t), mk.beta, self.h
        B, A, n, E = np.broadcast_arrays(*(np.asarray(v, float) for v in (B, A, n, E)))
        be = b + self.mk.rfnbo_floor[t]
        g = np.maximum((1 - be) * st.g0 + be * G_BIO, 10.0)
        cb = (G - g) * E / 1e6
        acb = cb + B - ru.repay_ratio * A
        ni = np.minimum(n, N_MAX).astype(int)
        keep = ni if ru.cumulative_escalation else np.zeros_like(ni)   # count after a year without penalty
        pen = np.broadcast_to(self.penalty(t, g, n), acb.shape)

        def W(Bn, An, nn):
            """beta x expected continuation; exit loses the bank if the surplus is ship-bound."""
            v = interp_V(V_next, self.B_grid, self.A_grid, Bn, An, nn)
            exit_val = 0.0 if ru.exit_loses_bank else -p * Bn
            return beta * ((1 - h) * v + h * exit_val)

        # surplus: bank x (on grid or all of it), sell the rest
        best = np.full(acb.shape, np.inf); act = np.full(acb.shape, BANK_SELL)
        Bn = np.zeros(acb.shape); An = np.zeros(acb.shape); nn = np.zeros(acb.shape)
        sur = acb >= 0
        if sur.any():
            a_s = acb[sur]
            cands = np.concatenate([np.broadcast_to(self.B_grid, a_s.shape + self.B_grid.shape),
                                    a_s[..., None]], axis=-1)
            cands = np.where(cands <= a_s[..., None], cands, np.nan)
            sold = a_s[..., None] - cands
            ks = keep[sur][..., None]
            if not (ru.pooling and access):                       # surplus cannot be sold: bank it or let it lapse
                c = W(cands, 0.0, ks) + 0.0 * sold
            else:
                c = -p * sold + mk.pool_fee * (sold > 1e-9) + W(cands, 0.0, ks)
            c = np.where(np.isnan(cands), np.inf, c)
            # option 1: sell everything (bank 0, candidate index 0); option 2: best positive bank
            c_sell = c[..., 0]
            kb = 1 + np.argmin(c[..., 1:], axis=-1)
            c_bank = np.take_along_axis(c, kb[..., None], -1)[..., 0]
            if self.lam_bank > 0:
                m = np.minimum(c_sell, c_bank)
                e_s = np.exp(-(c_sell - m) / self.lam_bank)
                e_b = np.exp(-(c_bank - m) / self.lam_bank)      # 0 if banking infeasible (inf)
                best[sur] = m - self.lam_bank * np.log(e_s + e_b)
                if rng is not None:
                    bank = rng.random(c_sell.shape) < e_b / (e_s + e_b)
                else:
                    bank = c_bank < c_sell
            else:
                bank = c_bank < c_sell
                best[sur] = np.minimum(c_sell, c_bank)
            k = np.where(bank, kb, 0)
            Bn[sur] = np.take_along_axis(np.nan_to_num(cands), k[..., None], -1)[..., 0]
            nn[sur] = keep[sur]

        # deficit: buy, pay, or borrow
        dfc = ~sur
        if dfc.any():
            D = -acb[dfc]
            kd = keep[dfc]
            c_buy = (p + mk.phi) * D + mk.pool_fee + W(0.0, 0.0, kd)
            if not (ru.pooling and access):
                c_buy = np.full_like(D, np.inf)
            c_pay = pen[dfc] * D + W(0.0, 0.0, np.minimum(ni[dfc] + 1, N_MAX))
            cap = np.inf if ru.borrow_cap is None else ru.borrow_cap * G * E[dfc] / 1e6
            can = np.ones_like(D, bool) if not ru.no_consecutive_borrow else A[dfc] <= 1e-9
            if ru.all_or_nothing:
                Ab, rest = D, 0.0
                can &= D <= cap
            else:
                Ab = np.minimum(D, cap); rest = D - Ab
            exit_borrow = ru.repay_ratio * pen[dfc] * Ab          # Art. 20(4)
            v_b = interp_V(V_next, self.B_grid, self.A_grid, 0.0, Ab, kd)
            c_bor = pen[dfc] * rest + beta * ((1 - h) * v_b + h * exit_borrow)
            c_bor = np.where(can, c_bor, np.inf)
            opts = np.stack([c_buy, c_pay, c_bor], -1)
            if self.lam_bank > 0:
                # logit over buy / pay / borrow (same scale as bank-vs-sell): smooths the kink where
                # ships are indifferent between paying the penalty and buying at the pool price
                mn = opts.min(-1, keepdims=True)
                e = np.exp(-(opts - mn) / self.lam_bank)
                best[dfc] = mn[..., 0] - self.lam_bank * np.log(e.sum(-1))
                if rng is not None:
                    pr = e / e.sum(-1, keepdims=True)
                    k = (pr.cumsum(-1) < rng.random(pr.shape[:-1])[..., None]).sum(-1).clip(0, 2)
                else:
                    k = np.argmin(opts, -1)
            else:
                k = np.argmin(opts, -1)
                best[dfc] = np.take_along_axis(opts, k[..., None], -1)[..., 0]
            act[dfc] = np.array([BUY, PAY, BORROW])[k]
            An[dfc] = np.where(k == 2, Ab, 0.0)
            nn[dfc] = np.where(k == 1, np.minimum(ni[dfc] + 1, N_MAX), kd)
        return best, act, Bn, An, nn

    # hooks overridden by the biofuel-shock model (src/model/bio_shock.py)
    def on_year(self, t):
        pass

    def next_V(self, sol, t):
        return sol.V[t + 1]

    def price(self, t):
        return self.mk.pool_price[t]

    def cbio(self, t):
        """Renewable premium per bio-equivalent GJ: the ship's cost class x the market multiplier."""
        return self.st.c_bio * self.mk.ren_mult[t]

    def penalty(self, t, g, n):
        """EUR (real 2025) per t of remaining deficit: Annex IV with escalation, or price-linked.
        The EUR 2,400 is nominal, so inflation erodes it unless the rules index it."""
        if self.ru.price_linked_penalty is not None:
            return self.ru.price_linked_penalty * self.price(t) * np.ones_like(np.asarray(g, float))
        pen = penalty_per_t(g, np.where(self.ru.escalation, np.minimum(n, N_MAX), 0))
        if not self.ru.penalty_indexed:
            pen = pen / (1 + self.mk.inflation) ** (self.years[t] - 2025)
        return pen

    def fixed_costs(self, t, b, E):
        """Biofuel premium and ETS cost (EUR) for share b and energy E."""
        st, mk = self.st, self.mk
        bio = self.cbio(t) * b * E / 1e3 + mk.bio_fixed * (b > 0) + mk.rfnbo_premium[t] * mk.rfnbo_floor[t] * E / 1e3
        ets = mk.ets_price[t] * mk.ets_share[t] * (1 - b) * st.ttw_co2 * E / 1e6
        return bio + ets

    def q_values(self, t, V_next, B, A, n):
        """Expected cost of each biofuel share, before E is known. Shape (..., len(B_GRID))."""
        B, A, n = (np.asarray(v, float)[..., None] for v in (B, A, n))
        out = []
        for b in B_GRID:
            if b > self.mk.b_max[t] + 1e-9:                  # above the technical cap: not available
                out.append(np.full(np.broadcast(B, A, n).shape[:-1], np.inf))
                continue
            c, *_ = self.stage(t, V_next, B, A, n, b, self.E_nodes)
            if self.theta > 0:                     # some years the ship cannot use pools
                c0, *_ = self.stage(t, V_next, B, A, n, b, self.E_nodes, access=False)
                c = (1 - self.theta) * c + self.theta * c0
            c = c + self.fixed_costs(t, b, self.E_nodes)
            out.append((c * self.E_w).sum(-1))
        return np.stack(out, -1)

    def softmin(self, Q):
        """Expected cost under logit choice (= min when logit_scale is 0)."""
        if self.lam <= 0:
            return Q.min(-1)
        m = Q.min(-1, keepdims=True)
        with np.errstate(invalid="ignore"):
            return (m - self.lam * np.log(np.exp(-(Q - m) / self.lam).sum(-1, keepdims=True)))[..., 0]

    def choose_b(self, Q, rng):
        if self.lam <= 0:
            return B_GRID[Q.argmin(-1)]
        z = -(Q - Q.min(-1, keepdims=True)) / self.lam
        pr = np.exp(z); pr /= pr.sum(-1, keepdims=True)
        u = rng.random(Q.shape[0])[:, None]
        return B_GRID[(pr.cumsum(-1) < u).sum(-1).clip(0, len(B_GRID) - 1)]

    # ---------------------------------------------------------------- backward induction
    def solve(self) -> Solution:
        nB, nA = len(self.B_grid), len(self.A_grid)
        V = np.zeros((self.T + 1, nB, nA, N_MAX + 1))
        p_T = self.mk.pool_price[-1]
        V[self.T] = (-p_T * self.B_grid[:, None, None]
                     + self.ru.repay_ratio * (p_T + self.mk.phi) * self.A_grid[None, :, None]
                     + 0 * np.arange(N_MAX + 1)[None, None, :])
        b_star = np.zeros((self.T, nB, nA, N_MAX + 1))
        Bg, Ag, Ng = np.meshgrid(self.B_grid, self.A_grid, np.arange(N_MAX + 1), indexing="ij")
        for t in range(self.T - 1, -1, -1):
            Q = self.q_values(t, V[t + 1], Bg, Ag, Ng)
            k = Q.argmin(-1)
            V[t] = self.softmin(Q)
            b_star[t] = B_GRID[k]
        return Solution(V, b_star, self.B_grid, self.A_grid)

    # ---------------------------------------------------------------- forward simulation
    def simulate(self, sol: Solution, n_ships=5000, seed=0, sigma_scale=1.0):
        """Simulate a population; exiting ships are replaced by new ones with an empty bank."""
        rng = np.random.default_rng(seed)
        B = np.zeros(n_ships); A = np.zeros(n_ships); n = np.zeros(n_ships)
        rows = []
        for t in range(self.T):
            self.on_year(t)
            V_next = self.next_V(sol, t)
            Q = self.q_values(t, V_next, B, A, n)
            b = self.choose_b(Q, rng)
            E = self.st.E_median_MJ * np.exp(sigma_scale * self.st.sigma_e * rng.standard_normal(n_ships))
            cost = np.zeros(n_ships); act = np.zeros(n_ships, int)
            Bn = np.zeros(n_ships); An = np.zeros(n_ships); nn = np.zeros(n_ships)
            acc = rng.random(n_ships) >= self.theta
            for bv in np.unique(b):
                for av in (True, False):
                    m = (b == bv) & (acc == av)
                    if not m.any():
                        continue
                    c, a_, Bn[m], An[m], nn[m] = self.stage(t, V_next, B[m], A[m], n[m], bv, E[m], rng, access=av)
                    act[m] = a_
                    cost[m] = self.fixed_costs(t, bv, E[m])
            be = b + self.mk.rfnbo_floor[t]
            g = np.maximum((1 - be) * self.st.g0 + be * G_BIO, 10.0)
            acb = (self.G[t] - g) * E / 1e6 + B - self.ru.repay_ratio * A
            sold = np.where((act == BANK_SELL) & acc, np.maximum(acb - Bn, 0.0), 0.0) if self.ru.pooling else 0.0 * acb
            bought = np.where(act == BUY, -acb, 0.0)
            p, phi = self.price(t), self.mk.phi
            pen = self.penalty(t, g, n)
            bio = self.cbio(t) * b * E / 1e3
            ets = self.mk.ets_price[t] * self.mk.ets_share[t] * (1 - b) * self.st.ttw_co2 * E / 1e6
            in_pool = (sold > 1e-9) | (act == BUY)
            paid_pen = np.where(act == PAY, pen * np.maximum(-acb, 0), 0.0)
            payer = act == PAY
            gap_t = np.where(payer, np.maximum(-acb, 0), 0.0)
            rows.append({"year": int(self.years[t]),
                         "cost_bio": bio.mean(), "cost_ets": ets.mean(), "cost_fee": (self.mk.pool_fee * in_pool).mean(),
                         "cost_pool_net": (bought * (p + phi) - sold * p).mean(),
                         "cost_intermediation": (bought * phi).mean(), "cost_penalty": paid_pen.mean(),
                         "energy_GJ": E.mean() / 1e3,
                         "bio_abate_t": (b * E * (self.st.g0 - G_BIO) / 1e6).mean(),
                         "borrow_t": An.mean(),
                         "bio_GJ": (b * E / 1e3).mean(),
                         "mean_b": b.mean(),
                         "sold_t": sold.mean(), "bought_t": bought.mean(),
                         "share_in_pool": ((sold > 1e-9) | (act == BUY)).mean(),
                         "share_bank_or_sell": (act == BANK_SELL).mean(), "share_buy": (act == BUY).mean(),
                         "share_pay": (act == PAY).mean(), "share_borrow": (act == BORROW).mean(),
                         "mean_bank_t": Bn.mean(), "mean_fixed_cost_eur": cost.mean(),
                         "gap_t": gap_t.mean(),                                    # deficit paid for, not abated
                         "payer_repeat": (payer & (n >= 1)).mean(),               # payers who paid last year too
                         "escal_paid": (payer * (1 + np.where(self.ru.escalation, np.minimum(n, N_MAX), 0) / 10)).mean()})
            stay = rng.random(n_ships) >= self.h
            # value of surplus that leaves the model: transferable bank of exiting ships (sold),
            # and every ship's bank at the end of the horizon (valued at the pool price, as in V_T)
            credit = np.where(~stay & (not self.ru.exit_loses_bank), p * Bn, 0.0)
            if t == self.T - 1:
                credit = p * Bn
            rows[-1]["cost_bank_credit"] = -credit.mean()
            B, A, n = np.where(stay, Bn, 0.0), np.where(stay, An, 0.0), np.where(stay, nn, 0.0)
        import pandas as pd
        return pd.DataFrame(rows)


def interp_V(V, B_grid, A_grid, Bq, Aq, nq):
    """Bilinear interpolation of V(B, A, n) at (Bq, Aq) for integer n; clamps outside the grid."""
    Bq, Aq, nq = np.broadcast_arrays(np.asarray(Bq, float), np.asarray(Aq, float), np.asarray(nq))
    nq = np.clip(nq.astype(int), 0, V.shape[2] - 1)
    ib = np.clip(np.searchsorted(B_grid, Bq) - 1, 0, len(B_grid) - 2)
    ia = np.clip(np.searchsorted(A_grid, Aq) - 1, 0, len(A_grid) - 2)
    wb = np.clip((Bq - B_grid[ib]) / (B_grid[ib + 1] - B_grid[ib]), 0, 1)
    wa = np.clip((Aq - A_grid[ia]) / (A_grid[ia + 1] - A_grid[ia]), 0, 1)
    v00 = V[ib, ia, nq]; v10 = V[ib + 1, ia, nq]; v01 = V[ib, ia + 1, nq]; v11 = V[ib + 1, ia + 1, nq]
    # beyond the largest bank point, extrapolate linearly (a large bank keeps its marginal value)
    over = np.maximum(Bq - B_grid[-1], 0)
    slope = (V[-1, ia, nq] - V[-2, ia, nq]) / (B_grid[-1] - B_grid[-2])
    v = (1 - wb) * ((1 - wa) * v00 + wa * v01) + wb * ((1 - wa) * v10 + wa * v11)
    return v + over * slope
