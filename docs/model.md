# Model

The model has two layers. Layer 1 is a ship-level dynamic model of FuelEU compliance in which two
markets clear every year: the pool market (FuelEU Art. 21) and the market for renewable fuel.
Layer 2 is an aggregate competitive-storage model of the fleet's compliance bank under common
fuel-price shocks. Code: `src/model/`. Regulation (EU) 2023/1805 is cited as "FuelEU", Directive
(EU) 2023/959 as "ETS".

## 1. Time, units, prices

Years t = 2025, …, 2055; results are reported to 2050 and 2051–2055 are run-out years at the 2050
limit. Energy E in MJ within FuelEU scope; GHG intensity g in g CO2eq/MJ; compliance balances in
t CO2eq, CB = (G_t − g)·E/10⁶. Money in real 2025 euros; discount factor β = 1/1.08.

## 2. Regulation

| Element | Model | Source |
|---|---|---|
| Limit G_t | 89.34 (2025–29), 85.69 (2030–34), 77.94 (2035–39), 62.90 (2040–44), 34.64 (2045–49), 18.23 (2050–) g/MJ | FuelEU Art. 4(2) |
| Penalty per t of remaining deficit | 2,400·10⁶/(41,000·g) × (1 + n/10), n = consecutive penalty periods before this one, n ≤ 10 | Annex IV Part B; Art. 23(2) |
| Real value of the penalty | the €2,400 is nominal and falls 2%/yr in real terms; the counterfactual "indexed" keeps it constant | Art. 23(10) allows adjustment |
| Borrowing | up to 2% of G_t·E_t, all or nothing, repaid ×1.1 next year, not in consecutive years, not in a pool year; a ship that leaves owes the penalty on 1.1× the borrowed amount | Art. 20(2)–(4), 21(7) |
| Banking | surplus carried forward by the same ship; lost when the ship leaves EU trade | Art. 20(1) |
| Pooling | surplus sold to and deficits bought from a pool at the pool price | Art. 21 |
| RFNBO reward factor | 2 to 2033 | Art. 5(1) |
| RFNBO subtarget (scenario) | 2% of energy from 2034 | Art. 5(3) |
| ETS surrender share | 0.70 (2025), 1.00 from 2026; EUA €74.35 (2025), €80 after | ETS Art. 3gb |

## 3. Ships

**Types.** FuelEU ships in the 2025 MRV data (13,466 ships) form 14 types: container, ro-pax/ro-ro,
tanker, bulk/other and passenger ships on oil, and LNG ships split at 85 g/MJ (low and high methane
slip), each split at the group's median energy. A type has its ship count, median energy, the
distribution of intensities in the data, the s.d. of the log energy shock (0.35–0.58, from the MRV
panel, `src/calibrate_shocks.py`) and an exit hazard (share of ships present in year t and absent in
t + 1, 2018–2024; 0.09–0.29).

**Cost classes.** Each type is split into N equal-weight classes of renewable cost,
c = c̄·exp(ω), ω ~ N(−s²/2, s²), at quantiles (j + o)/N with a type-specific offset o so that classes
of different types do not switch at the same price. Each class takes an intensity from the type's
distribution, the cheapest renewable class with the highest intensity.

**Renewable share.** b is in bio-equivalent units: one unit abates as much as replacing all fossil
oil with biofuel (21.7 g/MJ well-to-wake). b ∈ {0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65,
0.80, 1.00, 1.17}; 1.17 is 100% e-fuel at 10 g/MJ. A ship's share is capped at 0.30 until 2034 (drop-in
blends) and the cap rises linearly to 1.17 by 2050 (engine and fuel-system conversion; scenarios 2045
and 2055). Intensity g = (1 − b)·g⁰ + b·21.7, at least 10 g/MJ.

## 4. A ship's problem

State at the start of year t: banked surplus B, last year's borrowing A, consecutive penalty count n.

1. The ship chooses b before energy use is known.
2. Energy E = E_med·exp(σ_e·z), z ~ N(0, 1), and pool access are realised. With probability θ the
   ship has no pool access this year (it cannot sell or buy; it can bank, borrow or pay).
3. Adjusted balance ACB = CB + B − 1.1·A.
   - Surplus: bank part of it, sell the rest at p_t (pool fee €100 if it sells).
   - Deficit D = −ACB: buy D at p_t + φ (plus the pool fee), pay the penalty, or borrow.
4. With the exit hazard h the ship leaves EU trade; its bank is lost and borrowing is settled at the
   penalty. A leaving ship is replaced by a new ship of its class with no bank.

Yearly cost: renewable premium c·μ_t·b·E/10³ (μ_t is the market premium multiplier, §5), ETS cost on
fossil tank-to-wake CO2, pool payments and fee, penalty. The ship minimises expected discounted cost
by backward induction over (B, A, n), with 7-point Gauss–Hermite quadrature for E. Terminal value in
2056: V = −p_T·B + 1.1·(p_T + φ)·A.

**Logit smoothing.** Choices are logit over the options with scale λ·E_med/10³: λ = 0.02 €/GJ for b,
λ = 0.05 €/GJ for selling all surplus versus banking the best amount, and for buy / pay / borrow.
Without smoothing, supply and demand in the pool jump where a class is indifferent, and no price
clears them. Results are checked with λ halved and doubled.

**Escalation counters.** Under the regulation n returns to 0 after a year without penalty. The
"cumulative" counterfactual keeps n (penalty years are counted without reset); "no escalation" fixes
the multiplier at 1.

## 5. Markets

**Pool market.** Each year the pool price p_t clears: Σ sold = Σ bought over all classes, weighted by
ship counts. φ = €20/t is the buyer's intermediation spread.

**Renewable fuel.** Renewables are counted in bio-equivalent GJ (0.0698 t CO2eq abated per GJ).

- Biofuel: premium C·(Q/Q̄_t)^(1/ε) per GJ, C = €22.4/GJ (2025), ε = 2. Q̄_t is the volume that meets
  the 2025 fleet's net requirement at each year's limit, Σ(g − G_t)·E/0.0698 over FuelEU ships in the
  MRV data, up to 2035; it then grows linearly to 2× the 2035 volume by 2050 (scenarios 1×, 3×).
- E-fuel (RFNBO) from 2035 at a delivered cost of 45→30 (low), 60→45 (central) or 80→70 (high) €/GJ
  from 2030 to 2050, VLSFO €10.2/GJ. Its premium per bio-equivalent GJ is
  s + (0.0698/r)(P_e − P_VLSFO − s), r = 0.0815 t/GJ (×2 to 2033), s = ETS saving per GJ. Supply is
  unlimited at that cost, or (scenario) limited to a capacity rising from 0 in 2035 to 400 PJ
  bio-equivalent in 2050, beyond which its cost rises with elasticity 2.

The multiplier μ_t clears Σ ships' renewable use = supply(μ_t), or equals the e-fuel cost.

**Solution.** Tatonnement on (p_t, μ_t) for all years together, with step sizes halved for a year
whose excess demand changes sign. When μ_t moves, p_t moves with the marginal renewable cost, then
p_t is corrected by its own excess demand. A run stops when every market clears (pool gap < 3% of
volume, renewable gap < 3% in logs), or, after at least 12 iterations, when all markets outside
2043–2047 clear and the 2040–2050 abatement gap has changed by less than 1% over three iterations.
In 2043–2047 the limit falls from 62.9 to 34.6 g/MJ and whole cost classes switch at once, so supply
moves in steps and no price clears these years exactly; aggregates are reported with and without
them, and bounded by assigning each unmatched tonne of 2040–2050 to the worst case (notebook,
Table B.2).

**Horizon.** The model runs to 2055 (`YEARS` in `params.py`); 2051–2055 are run-out years. Setting
the environment variable `FUELEU_HORIZON_END=2060` extends them; the `h2060_` experiments do this
themselves.

## 6. Calibration (2025)

| Parameter | Value | Target |
|---|---|---|
| Biofuel premium C | €22.4/GJ | MMMC 2025 average B30 premium (USD/EUR 1.13) |
| Cost spread s | 0.10 | 2025 average pool price €208/t (MMMC 2026, from OceanScore trade data) |
| Access loss θ | 0.075 | 3.5% of ships pay the penalty (about half of the 7% with no flexibility request) |
| Pool fee | €100 | 92% of ships in pools |
| Checks, not fitted | | 2% borrowing; 2025 price stable through the year |

The penalty-paying share in 2025 is inferred, so the escalation results are repeated with θ = 0.039
(2.1% paying) and θ = 0.108 (4.6% paying), and with a fixed 7.5% of ships that never use pools.

`src/experiments/calibration_check.py` simulates the fleet at the base-case equilibrium prices with one
parameter changed at a time and reports the 2025 targets (`results/calibration_check.csv`).

## 7. Numerical settings

Main runs: 5 cost classes per type (70 classes), 400 simulated ships per class, bank grid 18 points,
borrowing grid 10 points, 7 quadrature nodes, renewable shares {0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40,
0.50, 0.65, 0.80, 1.00, 1.17}. With the conversion cap, the largest share on this grid in 2045-2046 is
0.80, just below the 0.815 that a ship on fuel oil needs to meet the 2045 limit alone; the `grid15_`
runs add 0.85, 0.90 and 0.95. Checks: 7 classes per type; logit scales ×0.5 and ×2;
Monte Carlo variation by re-simulating the fleet at the equilibrium prices with 10 seeds. With 3
classes per type the abatement gap is about 20% smaller and the 2025 penalty-paying share falls to
2.6%, because the calibration was made with 5 classes and the coarser classes cut the high-cost
tail; 3 classes are therefore not used.

## 8. Layer 2: fleet bank under common shocks

The aggregate bank is the state of a competitive-storage model (Williams and Wright 1991; Deaton and
Laroque 1992; for permit banking Rubin 1996, Schennach 2000). With price-taking ships the competitive
equilibrium solves a planner's problem: minimise expected discounted compliance cost given the
fleet's yearly requirement from layer 1 and a biofuel supply curve hit by a common 3-state shock
(Rouwenhorst; s.d. of the log premium 0.45, persistence 0.6, from Rotterdam B30 premiums) and capped
by the e-fuel premium. The layer covers 2025–2055, like layer 1, and values the bank left after 2055
at the 2055 price. The penalty is that of a fuel-oil ship in real terms, or the layer-1 price where
that is higher (Annex IV divides by the ship's actual intensity, so a partly compliant ship's penalty
per tonne exceeds a fuel-oil ship's). Banking rules: ship-bound (the bank decays at the exit hazard: the energy-weighted mean of
the layer-1 types, 0.18, and the lowest group hazard, 0.09; weighted by the banks held in the layer-1
base case the rate is 0.14, `results/bank_exit_rate.csv`), transferable, and fully flexible
(borrowing open to all ships, repaid ×1.0). Without a shock and with the ship-bound bank the layer
reproduces the layer-1 price path in years without borrowing. Code: `src/model/storage_market.py`.

## References

Deaton, A., Laroque, G. (1992) On the behaviour of commodity prices. *Review of Economic Studies*
59(1), 1–23. · Rubin, J.D. (1996) A model of intertemporal emission trading, banking, and borrowing.
*Journal of Environmental Economics and Management* 31(3), 269–286. · Schennach, S.M. (2000) The
economics of pollution permit banking in the context of Title IV of the 1990 Clean Air Act
Amendments. *Journal of Environmental Economics and Management* 40(3), 189–210. · Williams, J.C.,
Wright, B.D. (1991) *Storage and Commodity Markets*. Cambridge University Press.
