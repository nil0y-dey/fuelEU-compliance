"""Fleet compliance bank under a common biofuel-price shock (layer 2).

With a common shock the pool price depends on the fleet's aggregate bank, as in any storage market,
so the bank is a state variable (Williams and Wright 1991; Deaton and Laroque 1992; for permit
banking Rubin 1996, Schennach 2000). With price-taking ships and no other market failure the
competitive equilibrium solves a planner's problem, minimum expected discounted compliance cost,
which is solved here by dynamic programming over the aggregate bank and the shock state.

Inputs from the layer-1 base equilibrium (results/fleet_base_central.csv), 2025-2055:
  - R_t, the abatement met by renewables (bio_abate_t);
  - the marginal renewable premium there, c_t = R_BIO p_t + s_t (EUR/GJ, s_t the ETS saving per
    GJ), so that without a shock the layer-1 pool price path p_t is reproduced (`check_deterministic`);
  - the per-ship renewable cap and the central e-fuel premium, which caps the renewable premium;
  - the penalty: the real penalty of a fuel-oil ship, or the layer-1 price where that is higher
    (Annex IV divides by the ship's actual intensity, so a partly compliant ship's penalty per
    tonne is higher than a fuel-oil ship's).
As in layer 1, the bank left at the end of 2055 is valued at the 2055 price, and results are
reported for the whole horizon.

Renewable premium per GJ: min(c_t m_z (A / R_t)^(1/eps), e_t), with m_z the common shock
(bio_shock.BioShock), eps the supply elasticity and e_t the e-fuel premium. Abatement beyond the
fleet cap, or above the penalty, is paid for at the (real) penalty.

Bank rules:
  ship_bound    FuelEU: the bank decays at the exit hazard h (base: the energy-weighted mean of the
                layer-1 type hazards; alternative: 0.09, the lowest group hazard, which favours
                the ship-bound bank); borrowing only by ships outside pools,
                up to 2% of G_t E_t, repaid x1.1, not in consecutive years
  transferable  as ship_bound, without the decay
  flexible      no decay; borrowing up to 2% of G_t E_t for all ships, repaid x1.0, consecutive allowed

Run from the repository root, after the base equilibrium:
    python -m src.model.storage_market
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bio_shock import BioShock, R_BIO
from .params import ROOT, YEARS, C_BIO, TTW_CO2_FOSSIL, Market, b_max_path, limits, penalty_per_t, ship_types
from .renewables import efuel_mult

RESULTS = ROOT / "results"
END = int(YEARS[-1])        # last year; the bank left after it is valued at that year's price
POOL_SHARE = 0.92           # share of ships in pools (2025), who cannot borrow


@dataclass
class Inputs:
    years: np.ndarray
    req: np.ndarray        # t CO2eq per year met by renewables at the reference point
    c: np.ndarray          # EUR/GJ marginal renewable premium at the reference point
    s: np.ndarray          # EUR/GJ ETS saving per GJ of renewable fuel
    e: np.ndarray          # EUR/GJ e-fuel premium per bio-equivalent GJ (ceiling on the premium)
    pen: np.ndarray        # EUR/t penalty: real penalty of a fuel-oil ship, at least the layer-1 price
    cap: np.ndarray        # t CO2eq borrowing limit, 2% of G_t E_t
    a_max: np.ndarray      # t CO2eq abatement at the per-ship renewable cap
    p_ref: np.ndarray      # EUR/t layer-1 pool price
    p_end: float           # EUR/t layer-1 pool price in END
    beta: float


def inputs(path=RESULTS / "fleet_base_central.csv") -> Inputs:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python -m src.experiments.run_2050 base_central")
    d = pd.read_csv(path).set_index("year")
    mk = Market()
    keep = YEARS <= END
    yrs = YEARS[keep]
    E = d.energy_GJ.loc[yrs].to_numpy()
    p = d.price.loc[yrs].to_numpy()
    s = (mk.ets_price * mk.ets_share)[keep] * TTW_CO2_FOSSIL / 1e3
    c = p * R_BIO + s
    e = efuel_mult("central")[keep] * C_BIO
    return Inputs(years=yrs, req=d.bio_abate_t.loc[yrs].to_numpy(), c=c, s=s, e=np.maximum(e, c),
                  pen=np.maximum(float(penalty_per_t(91.5, 0)) / (1 + mk.inflation) ** (yrs - 2025), p),
                  cap=0.02 * limits(yrs) * E * 1e3 / 1e6, a_max=b_max_path()[keep] * E * R_BIO,
                  p_ref=p, p_end=float(d.price.loc[END]), beta=mk.beta)


def fleet_hazard() -> float:
    """Energy-weighted mean exit hazard of the layer-1 ship types (2 decimals)."""
    ts = ship_types()
    w = np.array([t.n_ships * t.E_median_MJ for t in ts])
    return round(float(w @ np.array([t.exit_hazard for t in ts]) / w.sum()), 2)


@dataclass(frozen=True)
class BankRules:
    name: str
    decay: float           # share of the bank lost per year
    borrow_share: float    # share of ships that may borrow
    repay: float           # repayment ratio
    no_consecutive: bool


def rule_sets(h):
    return {"ship_bound": BankRules("ship_bound", h, 1 - POOL_SHARE, 1.1, True),
            "transferable": BankRules("transferable", 0.0, 1 - POOL_SHARE, 1.1, True),
            "flexible": BankRules("flexible", 0.0, 1.0, 1.0, False)}


class Storage:
    def __init__(self, inp: Inputs, shock: BioShock, rules: BankRules, eps=2.0, nB=900):
        self.i, self.r, self.eps = inp, rules, eps
        self.m, self.P, self.pi = shock.chain()
        self.T = len(inp.req)
        bmax = 10.0 * inp.req.max()
        bmin = -(inp.cap * rules.borrow_share).max() * rules.repay * 1.05
        neg = np.linspace(bmin, 0, 60)[:-1] if rules.borrow_share > 0 else np.array([])
        self.grid = np.concatenate([neg, bmax * np.linspace(0, 1, nB) ** 2])

    def premium(self, t, z, a):
        """Marginal renewable premium (EUR/GJ) at abatement a."""
        i = self.i
        return np.minimum(i.c[t] * self.m[z] * (np.maximum(a, 0) / i.req[t]) ** (1 / self.eps), i.e[t])

    def mc(self, t, z, a):
        """Marginal compliance cost (EUR/t) at abatement a."""
        return (self.premium(t, z, a) - self.i.s[t]) / R_BIO

    def a_switch(self, t, z):
        """Abatement at which the biofuel premium reaches the e-fuel premium."""
        i = self.i
        return i.req[t] * (i.e[t] / (i.c[t] * self.m[z])) ** self.eps if np.isfinite(i.e[t]) else np.inf

    def a_pen(self, t, z):
        """Most abatement used: where the marginal cost reaches the penalty, or the fleet cap."""
        i = self.i
        top = i.pen[t] * R_BIO + i.s[t]
        if i.e[t] < top:
            return i.a_max[t]
        return min(i.req[t] * (top / (i.c[t] * self.m[z])) ** self.eps, i.a_max[t])

    def split(self, t, z, y):
        a = np.minimum(y, self.a_pen(t, z))
        return a, y - a

    def resource_cost(self, t, z, a):
        """Area under the renewable supply curve net of the ETS saving (EUR)."""
        i, k = self.i, 1 / self.eps
        ab = np.minimum(a, self.a_switch(t, z))
        bio = i.c[t] * self.m[z] * (ab / R_BIO) * (ab / i.req[t]) ** k / (1 + k)
        efuel = np.where(a > ab, i.e[t] * (a - ab) / R_BIO, 0.0) if np.isfinite(i.e[t]) else 0.0
        return bio + efuel - i.s[t] * a / R_BIO

    def spend(self, t, z, a):
        """What ships pay for renewables at the market premium, net of the ETS saving (EUR)."""
        return (self.premium(t, z, a) - self.i.s[t]) * a / R_BIO

    def K(self, t, z, y):
        a, u = self.split(t, z, y)
        return self.resource_cost(t, z, a) + self.i.pen[t] * u

    def next_bank(self, x):
        return np.where(x >= 0, (1 - self.r.decay) * x, self.r.repay * x)

    def solve(self):
        g, T, i = self.grid, self.T, self.i
        V = np.tile(-g * i.p_end, (3, 1))                                         # (3, nB) after END
        self.pol = np.zeros((T, 3, len(g)))
        for t in range(T - 1, -1, -1):
            EV = self.P @ V
            Bn = self.next_bank(g)
            lb = -i.cap[t] * self.r.borrow_share
            Vn = np.empty_like(V)
            for z in range(3):
                W = i.beta * np.interp(Bn, g, EV[z])                              # value of ending at x
                y = g[None, :] - g[:, None] + i.req[t]                            # (B, x)
                tot = self.K(t, z, np.maximum(y, 0)) + W[None, :]
                bad = (y < -1e-9) | (g[None, :] < lb)
                bad |= (y > self.a_pen(t, z)) & (g[None, :] > 0)                  # penalties cannot be banked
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
                p[w] = np.where(u[w] > 1e-6, i.pen[t], self.mc(t, k, a[w]))
                res[w] = self.resource_cost(t, k, a[w]) + i.pen[t] * u[w]
                sp[w] = self.spend(t, k, a[w]) + i.pen[t] * u[w]
            for k_, v in [("price", p), ("a", a), ("u", u), ("bank", np.maximum(x, 0)), ("res", res),
                          ("spend", sp), ("z", z), ("borrow", np.maximum(-x, 0))]:
                out[k_][:, t] = v
            B = self.next_bank(x)
            if t < T - 1:
                z = (rng.random(n)[:, None] > np.cumsum(self.P, 1)[z]).sum(1)
        credit = i.beta ** T * B * i.p_end                      # bank left after END
        out["pv_res"] = out["res"] @ disc - credit
        out["pv_spend"] = out["spend"] @ disc - credit
        return out


def summarise(o, rules, sigma, eps, h, rho, years):
    lp = np.log(np.maximum(o["price"], 1.0))
    t30, t39, t44 = (list(years).index(y) for y in (2030, 2039, 2044))
    r = {"rules": rules, "sigma": sigma, "rho": rho, "eps": eps, "exit_hazard": h,
         "pv_cost_bn": o["pv_res"].mean() / 1e9, "pv_cost_sd_bn": o["pv_res"].std() / 1e9,
         "pv_cost_p95_bn": np.percentile(o["pv_res"], 95) / 1e9,
         "pv_spend_bn": o["pv_spend"].mean() / 1e9,
         "price_sd_log": lp.std(0).mean(),
         "mean_bank_Mt": o["bank"].mean() / 1e6, "bank_2039_Mt": o["bank"][:, t39].mean() / 1e6,
         "bank_2044_Mt": o["bank"][:, t44].mean() / 1e6,
         "p95_max_bank_Mt": np.percentile(o["bank"].max(1), 95) / 1e6,
         "mean_borrow_Mt": o["borrow"].mean() / 1e6,
         "penalty_share": o["u"].sum() / (o["u"].sum() + o["a"].sum()),
         "share_years_penalty": (o["u"] > 1e-6).mean()}
    for k, lab in enumerate(["low", "mid", "high"]):
        w = o["z"][:, t30] == k
        r[f"price_2030_{lab}"] = o["price"][w, t30].mean() if w.any() else np.nan
    return r


def check_deterministic(inp: Inputs, h: float):
    """No shock: ship-bound banking must reproduce the layer-1 price path (validation V3)."""
    st = Storage(inp, BioShock(sigma=0.0), rule_sets(h)["ship_bound"]).solve()
    o = st.simulate(n=200)
    return pd.DataFrame({"year": inp.years, "layer1_price": inp.p_ref, "layer2_price": o["price"].mean(0),
                         "bank_Mt": o["bank"].mean(0) / 1e6, "borrow_Mt": o["borrow"].mean(0) / 1e6})


def main(sigmas=(0.0, 0.30, 0.45, 0.55), epss=(1.0, 2.0, 4.0), rho_pairs=((0.3, 0.42),)):
    """Rho 0.3 with sigma 0.42 fits the observed premium changes as well as rho 0.6 with sigma 0.45."""
    inp = inputs()
    hs = (fleet_hazard(), 0.09)
    chk = check_deterministic(inp, hs[0])
    chk.round(3).to_csv(RESULTS / "storage_check.csv", index=False)
    print(chk.round(1).to_string(index=False), flush=True)
    runs = [(h, eps, sigma, 0.6) for h in hs for eps in epss for sigma in sigmas]
    runs += [(hs[0], 2.0, sigma, rho) for rho, sigma in rho_pairs]
    rows = []
    for h, eps, sigma, rho in runs:
        for name, rules in rule_sets(h).items():
            if h != hs[0] and name != "ship_bound":
                continue                                   # the exit hazard only affects the ship-bound bank
            st = Storage(inp, BioShock(sigma=sigma, rho=rho), rules, eps=eps).solve()
            rows.append(summarise(st.simulate(), name, sigma, eps, h, rho, inp.years))
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "storage_summary.csv", index=False)
    base = d[d.exit_hazard == hs[0]].set_index(["eps", "sigma", "rho", "rules"]).pv_cost_bn
    gains = []
    for _, r in d[d.rules == "ship_bound"].iterrows():
        key = (r.eps, r.sigma, r.rho)
        gains.append({"exit_hazard": r.exit_hazard, "eps": r.eps, "sigma": r.sigma, "rho": r.rho,
                      "ship_bound_bn": r.pv_cost_bn,
                      "gain_transferable_bn": r.pv_cost_bn - base[key + ("transferable",)],
                      "gain_flexible_bn": r.pv_cost_bn - base[key + ("flexible",)]})
    g = pd.DataFrame(gains)
    g["gain_flexible_pct"] = 100 * g.gain_flexible_bn / g.ship_bound_bn
    g.to_csv(RESULTS / "storage_rule_gains.csv", index=False)
    print(g.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
