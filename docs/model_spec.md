# Model specification (v1, 30 Nov 2026)

Ship-level, multi-year compliance with FuelEU Maritime under uncertainty, closed with a pool market.
Every rule cites Regulation (EU) 2023/1805 (FuelEU) or Directive (EU) 2023/959 (ETS); every parameter
gives its value and source. Items marked **[decide]** need a choice before coding.

---

## 1. Time, agents, units

- **Years** t = 2025, …, 2039 (T = 15). Covers the limit steps in 2030 and 2035. Terminal value in §7.
- **Agents.** Ships grouped into representative types k = (ship group × fuel technology × size class).
  Each type has many identical-ex-ante ships that differ only in their shock draws.
- **Units.** Energy E in MJ (scope energy, §3). Intensity g in gCO2eq/MJ. Balances in tCO2eq:
  CB = (G − g) · E / 10⁶. Money in EUR (2025 prices).

## 2. Regulatory parameters (fixed by law)

| Symbol | Value | Source |
|---|---|---|
| G_t (limit) | 89.34 (2025–29), 85.69 (2030–34), 77.94 (2035–39) gCO2eq/MJ | FuelEU Art. 4(2); `data/raw/regulation/fueleu_limits.csv` |
| π(g, n) penalty per tCO2eq of remaining deficit | 2,400 · 10⁶ / (41,000 · g) × (1 + (n−1)/10); ≈ €642 at g = 91.16 | Annex IV(B)(a), Art. 23(2) |
| Borrow cap | A_t ≤ 0.02 · G_t · E_t / 10⁶ | Art. 20(2)(a) |
| Repayment | 1.1 · A_t deducted next year | Art. 20(2) |
| No consecutive borrowing | A_t = 0 if A_{t−1} > 0 | Art. 20(2)(b) |
| No borrowing in a pool year | A_t = 0 if ship pools in t | Art. 21(7) |
| Borrow then leave EU | avoided penalty × 1.1 due | Art. 20(4) |
| Banking | surplus to the same ship, carried forward | Art. 20(1), 21(6) |
| ETS surrender share θ_t | 0.70 (2025), 1.00 (2026+) of in-scope CO2 (CH4, N2O from 2026) | Dir. 2023/959 Art. 3gb |

## 3. Data-based primitives (from `src/data_process.py`, `src/calibrate_shocks.py`)

**Scope energy.** ln E_it = μ_k + η_t + τ_{k,t} + u_it, with u_it i.i.d. N(0, σ_e,k²).

| Parameter | Value | Source |
|---|---|---|
| σ_e (idiosyncratic) | 0.48 all years (robust 0.41); 0.44 excl. 2020, 2021, 2024. By group 0.35 (ro-ro) – 0.58 (LNG carrier) | `shock_params.csv` |
| σ_Δη (common, year-on-year) | 0.051 (base); grid {0, 0.05, 0.10, 0.20} in experiments | `shock_params.csv` |
| σ_Δτ (type) | 0.096 | `shock_params.csv` |
| Persistence beyond ship effect | none (ρ ≈ 0; estimate biased down by short panel) | `shock_params.csv` |
| Intensity shock σ_ν | 0.13 g/MJ (oil), 1.15 g/MJ (LNG), robust | `shock_params.csv` |
| Exit hazard h (ship leaves EU scope next year) | 0.25 | `shock_attrition.csv` |

Note: σ_e is an upper bound on true uncertainty (redeployment is not separable in public data).
Robustness: σ_e × {0.5, 0.75, 1}.

**Baseline intensity before biofuel** g⁰_k: oil ships 91.5 g/MJ (median; 10–90%: 90.9–91.7);
LNG ships 84.4 (10–90%: 80.9–88.8). From the 2025 panel.

**Representative types (2025, FuelEU candidates, 13,466 ships)** — share of scope energy:
container-oil 30%, ro-pax/ro-ro-oil 19%, tanker-oil 17%, bulk-oil 8%, passenger-oil 6%,
gas-LNG 5%, general cargo-oil 4%, container-LNG 3%, others < 3% each.
**Decided:** 14 types = {container, ro-pax/ro-ro, tanker, bulk/other, passenger} × oil, plus LNG
split at 85 g/MJ into low-slip (keeps surplus after 2030) and high-slip (in deficit from 2030), each
split into small/large at the group's median E. Built by `src/model/params.py::ship_types()`.

## 4. Decisions and timing within year t

1. Ship observes state s_t = (B_t, A_{t−1}, n_t, z_t) (§5) and its type k.
2. **Fuel decision before shocks:** biofuel energy share b_t ∈ {0, 0.05, …, b_max}, b_max = 0.30
   (B30, the common blend; enough to meet the limits to 2039 — the 2035 limit needs b ≈ 0.20 on an
   oil ship; B100 is an extension). LNG ships choose bio-LNG
   share instead.
3. Shocks realise: E_t, g_t = (1 − b_t)·g⁰_k + b_t·g_bio + ν_t.
4. CB_t = (G_t − g_t)·E_t/10⁶. Adjusted balance ACB_t = CB_t + B_t − 1.1·A_{t−1}.
5. **Flexibility choice after shocks**, given ACB_t:
   - ACB_t ≥ 0: bank x ≤ ACB_t, sell ACB_t − x into a pool at p_t (or keep all).
   - ACB_t < 0, deficit D = −ACB_t:
     (a) **borrow** A_t = D if A_{t−1} = 0 and D ≤ 0.02·G_t·E_t/10⁶ (all-or-nothing; partial = robustness);
     (b) **buy** D in a pool at p_t + φ;
     (c) **pay** π(g_t, n_t)·D;
     (mixing (b) and (c) is allowed; borrowing excludes pooling in the same year).
6. Pay costs; state updates; with probability h the ship leaves EU scope (exit, §7).

## 5. State and transitions

s_t = (B_t, A_{t−1}, n_t, z_t)
- B_{t+1} = x (banked amount); B = 0 after any deficit year.
- A_t = borrowed amount (0 or D); its presence bars borrowing next year.
- n_{t+1} = n_t + 1 if a penalty was paid in t, else 0 (n capped at 5).
- z_t: common-shock state (3-point Markov chain matching σ_Δη; i.i.d. in base case).
Grids: B on 25 points (0 to 3 × median |CB| of the type), A on the same grid; shocks by 7-point
Gauss–Hermite quadrature.

## 6. Costs per year

C_t = E_t·b_t·c_bio,i  (biofuel premium)
    + p^ETS_t · θ_t · e^TtW_t(b_t)          (ETS; bio TtW CO2 zero-rated)
    + p_t·(−sold) + (p_t + φ)·bought        (pool)
    + π(g_t, n_t)·(remaining deficit)        (penalty)

**Biofuel cost.** From MMMC 2025 averages (`fuel_prices_2025.csv`): B30 premium $311 per t VLSFO-eq,
abatement $363/tCO2eq ⇒ g_bio ≈ 21.7 g/MJ and a premium ≈ €22.4 per GJ of biofuel (USD/EUR 1.13).
Ships differ in bunkering access: c_bio,i = 22.4·exp(ω_i), ω_i ~ N(−s²/2, s²); **s is calibrated**
(§9). Bio-LNG for LNG ships: abatement $237/tCO2eq ⇒ premium per GJ derived the same way.

**ETS.** p^ETS: €74.35 (2025), then a path {flat €80, rising to €126 by 2030} as scenarios
(`eua_prices.csv`; 2030 consensus ~€126).

**Discount factor** β = 1/1.08 (8% cost of capital); robustness 5% and 12%.

**Pool fee** F: fixed cost per ship and year of joining a pool (verifier, contracts, broker);
placeholder €3,000, calibrated to the share of ships that pay the penalty instead (~3.5% in 2025).

## 7. Exit and terminal value

- With probability h = 0.25 a ship leaves EU scope at year end. Banked surplus is then worthless
  (bound to the ship; Art. 20(1)); an outstanding borrowing triggers the Art. 20(4) payment.
  This exit risk discounts the value of banking — a mechanism not in the permit-banking literature.
- Terminal value at T: V_{T+1}(B) = β·(1 − h)·E[p_{T+1}]·B (bank valued at the expected pool price);
  robustness: V = 0 and T = 2044.

## 8. Ship problem (Bellman)

V_t(s) = min_b E_{E,g} [ min_{x ∈ F(s, ACB)} { C_t(b, x) } + β·(1 − h)·E_z V_{t+1}(s′) + β·h·X(s′) ]

where F encodes §4 step 5 and X is the exit payoff (Art. 20(4) payment if A > 0, else 0).

## 9. Pool market and calibration

**Clearing.** Each year and common state z, the pool price p_t(z) equates surplus sold with deficit
bought over all types (weights = 2025 ship counts):
Σ_k w_k S_k(p, z) = Σ_k w_k D_k(p + φ, z). Ships take p_t(z) as given and expect the equilibrium
price function (rational expectations); solve by iterating on p_t(z).
Penalty bounds the price: p + φ ≤ π.

**Parameters calibrated to 2025 targets (each pins one parameter):**

| Parameter | Target | Value |
|---|---|---|
| s (spread of biofuel cost across ships) | pool price ≈ €208/tCO2eq (2025 avg) | MMMC 2026 |
| F (pool fee) | share paying the penalty ≈ 3.5% (half of the 7% with no request) | EC via Skuld; MMMC 2026 |
| φ (intermediation spread) | gap between quoted and post-deadline price (≈ €208 vs €170) | MMMC 2026 |
| check, not fitted | share pooling 92%, borrowing 2%, no request 7% | EC via Skuld |
| check, not fitted | LNG surplus ≈ ⅓ of required reduction | MMMC 2026 |
| check, not fitted | biodiesel = 68% of compliance fuel | MMMC 2026 |
| out of sample | 2026 outcomes when published | — |

**Early evidence for the borrowing check:** in the 2025 panel only 17% of deficit ships have a deficit
within the 2% cap; an oil ship at 91.5 g/MJ is 2.4% above the 2025 limit. The all-or-nothing cap thus
excludes most ships, consistent with the observed ~2% borrowing (Hypothesis H3).

## 10. Rule experiments (Section 5 of the proposal)

| Code | Rules |
|---|---|
| R0 | Free banking and borrowing (no cap, ratio 1, consecutive and pooled borrowing allowed), no exit loss |
| R1 | R0 + surplus bound to ship (exit loss) |
| R2 | R1 + 2% cap, all-or-nothing |
| R3 | R2 + 1.1 repayment, no consecutive borrowing |
| R4 | R3 + no borrowing in a pool year (= FuelEU without escalation) |
| R5 | R4 + penalty escalation (= FuelEU) |
| P2, P3 | R5 with penalty = κ·(average pool price), κ ∈ {2, 3}; band [floor, ceiling] (CCTS-, Korea-style) |
| Risk | two-regime hazard (IMO framework changes the limit path) with annual probability h_reg ∈ {0, 0.1, 0.2} |

**Outputs per experiment:** expected discounted cost per ship and fleet; biofuel timing (b_t path);
banking stock; share of ships paying penalties; pool price path; distribution of costs (risk).

## 11. Hypotheses (proposal v2) and where they are tested

- H1 threshold policy → policy functions b*(s), x*(s) under R5.
- H2 precautionary banking ↑ with σ_e and before 2030/2035 → R5 across σ_e grid.
- H3 all-or-nothing cap → borrowing rare → R2 vs R1; check against 2%.
- H4 pooling value ↓ with common-shock share → σ_Δη grid.
- H5 price-linked penalty → P2/P3 vs R5.

## 12. Implementation plan

1. `src/model/params.py` — all parameters above, loaded from `data/raw` and `data/processed`.
2. `src/model/ship_dp.py` — single type, fixed price path; backward induction; unit tests with
   hand-checked cases (deterministic E, one year; borrowing eligibility; escalation).
3. `src/model/market.py` — price-function iteration across types.
4. `src/experiments/run_rules.py` — R0–R5, P2–P3, robustness; writes `results/`.

Go/no-go check after step 2: does the policy show a non-trivial structure (thresholds that move
with σ_e, exit risk and the 2030 step)? If not, re-scope before steps 3–4.

**Result (30 Nov 2026, `src/experiments/go_no_go.py`): GO.** With a flat pool price the policy is
trivial (no biofuel, no banking). With a price path that steps up at 2030 and 2035: ships bank
before each step and draw down after it; exit risk cuts the bank held in 2029 from ~18,000 t to
~500 t for a large high-slip LNG ship; banking rises with shock size (16,400 → 18,100 t when σ
doubles); biofuel is bang-bang (0 or B30) at a price threshold, so heterogeneous biofuel cost is
needed for smooth fleet behaviour. The policy depends heavily on the price path, so step 3 (market
equilibrium) is essential.

## 13. Market equilibrium (30 Nov 2026, `src/model/market.py`)

**Solution method.** Price adjustment on the whole 2025–2039 path with a per-year adaptive step
(halved when the supply–demand gap changes sign). 14 types × 5 biofuel-cost classes; each type gets
its own quantile offset, so the 70 switching prices are spread out rather than stacked on 5 values.
Light smoothing: logit 0.02 EUR/GJ over the biofuel grid; binary logit 0.05 EUR/GJ between
"sell all surplus" and "bank the best amount". Exit hazard by ship group from the data (ro-pax/ro-ro
0.09, container 0.15, LNG 0.15, passenger 0.19, tanker 0.22, bulk/other 0.29).

**Lesson recorded for the paper's appendix.** A first version smoothed with a logit over all 19
bank amounts (scale 0.2): it converged but produced spurious banking (~30% of surplus banked at a
flat price, where the exact answer is 0). Fixed by the binary bank choice and smaller scales;
`tests/test_ship_dp.py::test_no_banking_at_flat_prices` guards against it.

**First converged run (spread s = 0.3, not yet calibrated; 15 iterations, max gap 2.6%).**

| | 2025 | 2026–28 | 2029 | 2030–33 | 2034 | 2035–39 |
|---|---|---|---|---|---|---|
| Pool price (EUR/t) | 124 | ~98 | 120 | 153–160 | 175 | 223–236 |
| Fleet bank (Mt) | 0.01 | ~0.02–0.1 | 0.90 | ~0.02–0.2 | 2.27 | ~0.03 |

- Banking happens only in the years before the 2030 and 2035 limit steps. The price ratio across
  each step is 1.27, which equals 1/(β(1−h)) for h ≈ 0.15: the arbitrage condition for banking with
  exit risk holds exactly in equilibrium.
- The 2026 price falls because the ETS surrender share rises from 70% to 100%, which makes biofuel
  relatively cheaper.
- Share of ships in pools 97% (observed 92%); borrowing ~0% in 2025, ~0.8% from 2026 (observed 2%);
  no penalties.

**Calibration still to do.** (1) Spread s to the 2025 price of EUR 208 (now 124 at s = 0.3 → lower s).
(2) Within-type intensity spread (MGO vs HFO/VLSFO ships): all oil ships of a type now share the
median 91.5 g/MJ, above the 2% borrowing cap, so no one can borrow; in the data 17% of deficit ships
are under the cap. (3) Pool fee F to the ~3.5% penalty share, which also lowers the pool share.

## 14. Calibration (30 Nov 2026)

| Parameter | Value | Target | Model | Observed |
|---|---|---|---|---|
| Biofuel-cost spread s | 0.10 | 2025 pool price | €208.7 | €208 |
| Pool fee F | €2,300 per ship-year | 2025 share of ships in pools | 93% | 92% |
| (check) | — | 2025 share borrowing | 1.1% | 2% |
| (check) | — | LNG share of 2025 pool supply | 34% | about one third |
| (check, out of sample) | — | 2026 price | €178 | low of €170 (May 2026) |
| (not reproducible) | — | 2025 share paying penalty | ~0% | ~3.5% |
| (check) | — | fleet scope energy | 1,271 PJ | 1,313 PJ |

Also changed: within-type intensity spread (each cost class gets an intensity from the type's own
distribution, paired in reverse order), so ~20% of oil ships are under the 2% borrowing cap
(17% of deficit ships in the data); 2025 ETS price set to the observed €74.35.

**Penalty payers.** Raising F does not create penalty payers: ships switch to blending just
enough biofuel to comply alone, because biofuel (~€260/t) is far cheaper than the penalty
(~€640/t). The ~3.5% who paid in 2025 must face frictions outside the model (no access to biofuel
or a pool, small operators, inattention). Reported as a limitation; option: an exogenous share of
non-participants.

**Calibrated price path.** €209 (2025), ~€178 (2026–29), ~€203 (2030–34), ~€233 (2035–39).
Prices are pinned by the marginal biofuel cost net of ETS savings; they step up only ~14% at each
limit change.

**Main finding so far — banking is nearly worthless under FuelEU as calibrated.** The price rise
across each limit step (×1.14) is below the 1/(β(1−h)) ≈ 1.27 needed to make banking pay with
discounting and exit risk, so the fleet bank stays below 0.1 Mt. Borrowing is limited by the 2%
all-or-nothing cap (~1%). In practice FuelEU's flexibility works almost entirely through pooling.
To test next: (i) R0 (bank transferable, no exit loss) to measure what ship-bound banking costs;
(ii) biofuel-price uncertainty as a common shock, the one force that could make banking valuable
again; (iii) the price-linked penalty counterfactual.

## 15. First experiment results (30 Nov 2026, `src/experiments/run_rules.py`)

Present value 2025–2039 of real compliance cost (biofuel premium + pool fees + intermediation; ETS
and penalties reported separately), calibrated model:

| Experiment | Rules | PV real cost (EUR bn) | Notes |
|---|---|---|---|
| R5 | FuelEU | 17.86 | bank ≤ 0.09 Mt, borrowing 0.9%, no penalties |
| R3 | R5 without escalation | 17.86 | identical |
| R2 | + 1.0 repayment, consecutive borrowing allowed | 17.86 | borrowing 1.7% |
| R1 | + partial borrowing within the 2% cap | 17.86 | borrowing 2.3% |
| R0 | + surplus transferable / not lost on exit | 18.09 | bank up to 1.6 Mt; prices 2030/35 lower by €2/€5 |
| P2, P3 | penalty = 2x / 3x pool price | 17.85 / 17.87 | penalty never binds |
| R5_scarce, P2_scarce | biofuel 50% dearer | 26.41 / 26.41 | prices €345–397, still below the penalty |
| NoPool_R5 | FuelEU without pooling | 20.53 (+0.16 penalties) | bank 3.5 Mt, borrowing 14%, 2.8% pay penalty |
| NoPool_R0 | flexible rules without pooling | 20.88 | |

**Reading.** With pooling, FuelEU's banking, borrowing and penalty design changes aggregate cost by
under 0.1% (R0 at +1.3% is driven by extra early abatement to bank). The pool price is pinned by
the marginal biofuel cost, which stays far below the fixed penalty, so a price-linked penalty is
irrelevant too. Pooling is worth about EUR 2.7 bn (13% of real compliance cost) and is what makes the
other mechanisms redundant: without pools, ships bank 3.5 Mt, 14% borrow and 2.8% pay penalties
(close to the observed ~3.5% penalty share, consistent with penalty payers being ships without
pool access).

**Accounting fix (same day).** The first R0 run did not credit banked surplus that leaves the model
(still banked at the end of 2039, or held by an exiting ship under transferable banking), which
made R0 look 1.3% dearer. `cost_bank_credit` now values it at the pool price; rerun R0.

**Consequence for the paper.** The proposal's RQ2 (rules matter) and RQ4 (penalty design matters)
are not supported in the calibrated model; the robust result is that pooling dominates and makes
the flexibility design nearly irrelevant. Caveats before relying on this: no common biofuel-price
shock yet (the one force that could make banking valuable); pool modelled as frictionless apart
from F and phi; no-pooling runs value terminal banks at the default pool price.

## 16. Common biofuel-price shock (30 Nov 2026, `src/experiments/bio_shock_test.py`)

All ships share a biofuel-premium multiplier m_z (3-state Rouwenhorst chain, persistence 0.6,
stationary sd sigma of log m). The pool price moves with the marginal biofuel cost,
p_z = (m_z c_gross − s_ETS)/0.0698. Partial equilibrium: prices do not respond to banking, so
banking is overstated — an upper bound. 12 common paths × 150 ships per class; 14 types × 5 classes.

| sigma | 2030 price low/mid/high | PV private cost R5 (FuelEU) | PV private cost R0 (flexible) | R0 saving | mean fleet bank R5 / R0 (Mt) |
|---|---|---|---|---|---|
| 0 | 203 / 203 / 203 | 80.15 | 80.10 | 0.05 | 0.04 / 0.6 |
| 0.15 | 145 / 200 / 268 | 80.05 | 79.62 | 0.43 | 0.2 / 4.1 |
| 0.30 | 94 / 191 / 338 | 79.39 | 78.06 | 1.34 | 4.6 / 15.8 |
| 0.45 | 52 / 176 / 410 | 77.44 | 74.51 | 2.93 | 12.3 / 30.8 |

(EUR bn, 2025–2039, includes ETS ≈ 62 bn; real compliance cost ≈ 18 bn.)

**Reading.** With volatile biofuel prices, banking becomes valuable: ships blend more in cheap years
and bank. FuelEU's ship-bound surplus (lost when a ship leaves EU trade) forfeits much of that
value: at sigma = 0.30 the flexible rules save ~EUR 1.3 bn (~7% of real compliance cost), rising
steeply with volatility. So the "flexibility design is irrelevant" result holds only with stable
biofuel prices; the paper's question becomes how much biofuel-price risk there is and what the
ship-bound rule then costs.

**Needed before these numbers are publishable:** (1) sigma estimated from biofuel price data;
(2) general equilibrium with the shock (price responds to banking: p_t(z) cleared by approximate
aggregation over simulated paths), since partial equilibrium overstates banking (max banks of
40–100 Mt are not credible).
