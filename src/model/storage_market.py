"""Stochastic banking equilibrium as a competitive-storage model (spec section 18).

Why this module exists. The heterogeneous-ship equilibrium with a common biofuel shock
(shock_market.py) prices compliance by year and shock state only, p_t(z). With banking, the market
price also depends on the fleet's aggregate bank (as in any storage market), so p_t(z) cannot clear
the market along every shock history, and the solver did not converge (spec 17-18). The standard
fix in the storage literature (Williams and Wright 1991; Deaton and Laroque 1992) and in permit
banking (Rubin 1996; Schennach 2000) is to make the aggregate bank a state variable. With
price-taking ships and no other market failure, the competitive equilibrium is the solution of a
planner's problem (minimise expected discounted compliance cost), which we solve directly.

What comes from the ship-level model:
  - the yearly compliance requirement met by biofuel, R_t (bio_abate_t of the calibrated
    deterministic equilibrium, after pooling and LNG surplus),
  - the marginal biofuel premium at that point, c_t = R_BIO * p_t + s_t (EUR/GJ), so that with no
    shock the model reproduces the calibrated price path p_t (checked by `check_deterministic`),
  - the bank loss rate under ship-bound banking: the exit hazard. Base 0.09, the lowest group
    hazard (ro-pax/ro-ro), which is the most favourable value for FuelEU's rule; test 0.15.

Biofuel supply: the premium per GJ is c_t * m_z * (Q / Q_ref_t)^(1/eps). m_z is the common shock
(3-state chain, bio_shock.BioShock), eps the short-run supply elasticity (base 2; test 1, 4).

Banking rules (aggregate versions of the ship-level rules):
  R5   FuelEU: bank lost at rate h (ship-bound bank, ship exits); borrowing only by ships outside
       pools (share 1 - 0.93) up to 2% of G*E, repaid x1.1, not in consecutive years
  R5T  FuelEU with a transferable (company-level) bank: as R5 but no bank loss
  R0   flexible: no bank loss, borrowing up to 2% of G*E for all, repaid x1.0, consecutive allowed

Run from the repository root:
    python -m src.model.storage_market            # all sigma / eps / rule runs (~1 min)
"""
from dataclasses import dataclass
import sys
import numpy as np
import pandas as pd

from .params import Market, PROC, YEARS, limits, penalty_per_t, TTW_CO2_FOSSIL
from .bio_shock import BioShock, R_BIO

POOL_SHARE = 0.93          # calibrated share of ships in pools (spec 14)
B_MAX = 0.30               # highest blend share (the ship model's grid; B30 runs in unmodified engines)
PEN = float(penalty_per_t(91.5, 0))     # EUR per t of unmet deficit


@dataclass(frozen=True)
class BankRules:
    name: str
    decay: float           # share of the bank lost per year
    borrow_share: float    # aggregate borrowing cap, as a share of 0.02 * G_t * E_t
    repay: float           # repayment ratio
    no_consecutive: bool


def rule_sets(h=0.09):
    return {"R5": BankRules("FuelEU", h, 1 - POOL_SHARE, 1.1, True),
            "R5T": BankRules("FuelEU, transferable bank", 0.0, 1 - POOL_SHARE, 1.1, True),
            "R0": BankRules("Flexible", 0.0, 1.0, 1.0, False)}


@dataclass
class Inputs:
    req: np.ndarray        # t CO2eq per year met by biofuel at the reference point
    c: np.ndarray          # EUR/GJ marginal biofuel premium at the reference point
    s: np.ndarray          # EUR/GJ ETS saving per GJ of biofuel
    cap: np.ndarray        # t, 2% of G_t * E_t
    a_max: np.ndarray      # t CO2eq, abatement if the whole fleet blended B_MAX
    p_ref: np.ndarray      # EUR/t calibrated deterministic pool price
    beta: float


def inputs():
    f = PROC / "equilibrium_fleet.csv"
    d = pd.read_csv(f) if f.exists() else None
    if d is None or not {"bio_abate_t", "energy_GJ", "price"} <= set(d.columns):
        from .market import solve_equilibrium          # older file: re-solve the calibrated equilibrium
        eq = solve_equilibrium(p0=None if d is None else d.price.to_numpy())
        eq.fleet.to_csv(f)
        d = pd.read_csv(f)
    mk = Market()
    yrs = d.year.to_numpy()
    s = np.where(yrs == 2025, 74.35 * 0.70, 80.0) * TTW_CO2_FOSSIL / 1e3
    p = d.price.to_numpy()
    cap = 0.02 * limits(yrs) * d.energy_GJ.to_numpy() * 1e3 / 1e6
    a_max = B_MAX * d.energy_GJ.to_numpy() * R_BIO
    return Inputs(req=d.bio_abate_t.to_numpy(), c=p * R_BIO + s, s=s, cap=cap, a_max=a_max, p_ref=p,
                  beta=mk.beta)


class Storage:
    def __init__(self, inp: Inputs, shock: BioShock, rules: BankRules, eps=2.0, nB=900):
        self.i, self.r, self.eps = inp, rules, eps
        self.m, self.P, self.pi = shock.chain()
        self.T = len(inp.req)
        bmax = 10.0 * inp.req.max()
        bmin = -(inp.cap * rules.borrow_share).max() * rules.repay * 1.05
        u = np.linspace(0, 1, nB) ** 2
        neg = np.linspace(bmin, 0, 60)[:-1] if rules.borrow_share > 0 else np.array([])
        self.grid = np.concatenate([neg, bmax * u])

    # biofuel side
    def mc(self, t, z, a):
        """Marginal compliance cost (EUR/t) of a t CO2eq abated with biofuel."""
        i = self.i
        return (i.c[t] * self.m[z] * (np.maximum(a, 0) / i.req[t]) ** (1 / self.eps) - i.s[t]) / R_BIO

    def a_pen(self, t, z):
        """Most biofuel abatement used: where its marginal cost reaches the penalty, or the blend cap."""
        i = self.i
        return min(i.req[t] * ((PEN * R_BIO + i.s[t]) / (i.c[t] * self.m[z])) ** self.eps, i.a_max[t])

    def split(self, t, z, y):
        a = np.minimum(y, self.a_pen(t, z))
        return a, y - a

    def resource_cost(self, t, z, a):
        """Area under the biofuel supply curve net of the ETS saving (EUR)."""
        i, k = self.i, 1 / self.eps
        q = a / R_BIO
        return i.c[t] * self.m[z] * q * (a / i.req[t]) ** k / (1 + k) - i.s[t] * q

    def spend(self, t, z, a):
        """What ships pay for biofuel, net of the ETS saving (EUR)."""
        i = self.i
        return (i.c[t] * self.m[z] * (a / i.req[t]) ** (1 / self.eps) - i.s[t]) * a / R_BIO

    def K(self, t, z, y):
        a, u = self.split(t, z, y)
        return self.resource_cost(t, z, a) + PEN * u

    def next_bank(self, x):
        return np.where(x >= 0, (1 - self.r.decay) * x, self.r.repay * x)

    def terminal_price(self, z):
        t = self.T - 1
        return self.P[z] @ np.array([self.mc(t, k, self.i.req[t]) for k in range(3)])

    def solve(self):
        g, T, i = self.grid, self.T, self.i
        V = np.array([-g * self.terminal_price(z) for z in range(3)])          # (3, nB) at T
        self.pol = np.zeros((T, 3, len(g)))
        for t in range(T - 1, -1, -1):
            EV = self.P @ V                                                       # (3, nB)
            Bn = self.next_bank(g)
            lb = -i.cap[t] * self.r.borrow_share
            Vn = np.empty_like(V)
            for z in range(3):
                W = i.beta * np.interp(Bn, g, EV[z])                              # value of ending at x
                y = g[None, :] - g[:, None] + i.req[t]                            # (B, x)
                tot = self.K(t, z, np.maximum(y, 0)) + W[None, :]
                bad = (y < -1e-9) | (g[None, :] < lb)
                bad |= (y > self.a_pen(t, z)) & (g[None, :] > 0)              # penalties cannot be banked
                if self.r.no_consecutive:
                    bad |= (g[:, None] < 0) & (g[None, :] < 0)
                tot = np.where(bad, np.inf, tot)
                k = tot.argmin(1)
                Vn[z] = tot[np.arange(len(g)), k]
                self.pol[t, z] = g[k]
            V = Vn
        self.V0 = V
        return self

    def simulate(self, n=20000, seed=1):
        rng = np.random.default_rng(seed)
        T, i, g = self.T, self.i, self.grid
        z = rng.choice(3, size=n, p=self.pi)
        B = np.zeros(n)
        disc = i.beta ** np.arange(T)
        out = {k: np.zeros((n, T)) for k in ["price", "a", "u", "bank", "res", "spend", "z", "borrow"]}
        for t in range(T):
            x = np.empty(n)
            for k in range(3):
                w = z == k
                x[w] = np.interp(B[w], g, self.pol[t, k])
            y = np.maximum(x - B + i.req[t], 0)
            a = np.empty(n); u = np.empty(n); p = np.empty(n); res = np.empty(n); sp = np.empty(n)
            for k in range(3):
                w = z == k
                a[w], u[w] = self.split(t, k, y[w])
                p[w] = np.where(u[w] > 1e-6, PEN, self.mc(t, k, a[w]))
                res[w] = self.resource_cost(t, k, a[w]) + PEN * u[w]
                sp[w] = self.spend(t, k, a[w]) + PEN * u[w]
            for k_, v in [("price", p), ("a", a), ("u", u), ("bank", np.maximum(x, 0)), ("res", res),
                          ("spend", sp), ("z", z), ("borrow", np.maximum(-x, 0))]:
                out[k_][:, t] = v
            B = self.next_bank(x)
            if t < T - 1:
                z = self._step(z, rng)
        ptT = np.array([self.terminal_price(k) for k in range(3)])[z]
        credit = i.beta ** T * B * ptT                          # bank left at the end, valued at T+1 price
        out["pv_res"] = out["res"] @ disc - credit
        out["pv_spend"] = out["spend"] @ disc - credit
        return out

    def _step(self, z, rng):
        u = rng.random(len(z))
        cum = np.cumsum(self.P, 1)[z]
        return (u[:, None] > cum).sum(1)


def summarise(o, name, sigma, eps, h):
    lp = np.log(np.maximum(o["price"], 1.0))
    yr = list(range(2025, 2025 + o["price"].shape[1]))
    t30 = yr.index(2030)
    r = {"rules": name, "sigma": sigma, "eps": eps, "h_R5": h,
         "pv_cost_bn": o["pv_res"].mean() / 1e9, "pv_cost_sd_bn": o["pv_res"].std() / 1e9,
         "pv_cost_p95_bn": np.percentile(o["pv_res"], 95) / 1e9,
         "pv_spend_bn": o["pv_spend"].mean() / 1e9,
         "price_2030_mean": o["price"][:, t30].mean(),
         "price_sd_log": lp.std(0).mean(),
         "mean_bank_Mt": o["bank"].mean() / 1e6, "p95_bank_Mt": np.percentile(o["bank"].max(1), 95) / 1e6,
         "mean_borrow_Mt": o["borrow"].mean() / 1e6,
         "penalty_share": o["u"].sum() / (o["u"].sum() + o["a"].sum()),
         "share_years_penalty": (o["u"] > 1e-6).mean()}
    for k, lab in enumerate(["low", "mid", "high"]):
        w = o["z"][:, t30] == k
        r[f"price_2030_{lab}"] = o["price"][w, t30].mean() if w.any() else np.nan
    return r


def check_deterministic(h=0.09):
    """No shock: R5 must reproduce the calibrated ship-level price path."""
    inp = inputs()
    st = Storage(inp, BioShock(sigma=0.0), rule_sets(h)["R5"]).solve()
    o = st.simulate(n=200)
    return pd.DataFrame({"year": np.arange(2025, 2025 + len(inp.p_ref)), "ship_level_price": inp.p_ref.round(1),
                         "storage_price": o["price"].mean(0).round(1), "bank_kt": (o["bank"].mean(0) / 1e3).round(0)})


def main(sigmas=(0.0, 0.30, 0.45, 0.55), epss=(1.0, 2.0, 4.0), hs=(0.09, 0.15),
         rho_pairs=((0.3, 0.42),)):
    out = PROC.parent.parent / "results"
    out.mkdir(exist_ok=True)
    print(check_deterministic().to_string(index=False), flush=True)
    inp = inputs()
    rows = []
    for h in hs:
        for eps in epss:
            for sigma in sigmas:
                for name, rules in rule_sets(h).items():
                    if h != hs[0] and name != "R5":
                        continue                                  # h only changes R5
                    st = Storage(inp, BioShock(sigma=sigma), rules, eps=eps).solve()
                    rows.append(summarise(st.simulate(), name, sigma, eps, h) | {"rho": 0.6})
    # persistence: (rho 0.3, sigma 0.42) also fits the observed premium changes (spec 17); rho 0.6 is in the grid
    for rho, sigma in rho_pairs:
        for name, rules in rule_sets(hs[0]).items():
            st = Storage(inp, BioShock(sigma=sigma, rho=rho), rules, eps=2.0).solve()
            rows.append(summarise(st.simulate(), name, sigma, 2.0, hs[0]) | {"rho": rho})
    d = pd.DataFrame(rows)
    # R5 rows for the second h reuse R5T / R0 from the first h
    base = d[d.h_R5 == hs[0]]
    gaps = []
    for (h, eps, sigma, rho), g in d.groupby(["h_R5", "eps", "sigma", "rho"]):
        b = base[(base.eps == eps) & (base.sigma == sigma) & (base.rho == rho)].set_index("rules").pv_cost_bn
        r5 = g.set_index("rules").pv_cost_bn["R5"]
        gaps.append({"h_R5": h, "eps": eps, "sigma": sigma, "rho": rho, "R5_bn": r5,
                     "gain_R5T_bn": r5 - b["R5T"], "gain_R0_bn": r5 - b["R0"],
                     "gain_R0_pct": 100 * (r5 - b["R0"]) / r5})
    d.to_csv(out / "storage_summary.csv", index=False)
    gp = pd.DataFrame(gaps)
    gp.to_csv(out / "storage_rule_gains.csv", index=False)
    cols = ["rules", "sigma", "rho", "eps", "h_R5", "pv_cost_bn", "pv_spend_bn", "price_sd_log", "mean_bank_Mt",
            "p95_bank_Mt", "mean_borrow_Mt", "price_2030_low", "price_2030_mid", "price_2030_high"]
    print(d[cols].round(3).to_string(index=False))
    print(gp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
