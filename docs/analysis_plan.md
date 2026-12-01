# Frozen model and analysis plan — Paper 1 (FuelEU Maritime)

Version 2, 30 Nov 2026 (locked; scope set by Claude at Niloy's request: a short, focused paper).
After this point every change goes in the change log (section 9) with its reason, and every
result is reported, including nulls and failed checks.

---

## 1. The paper in one paragraph

From 2040 FuelEU's limit falls faster than cheap biofuel can follow. Ships then choose between
e-fuels and the penalty, and the penalty is a fixed €2,400 per tonne of VLSFO-equivalent that
inflation erodes. **We ask whether the penalty becomes the price of compliance, how much abatement
is lost when it does, and whether the regulation's two safeguards work: the escalation factor for
repeat offenders and banking ahead of the 2040 step.** Working title: *When the penalty sets the
price: FuelEU Maritime after 2040.* Target: TR-D, about 8,000 words, 6–7 figures and tables.

## 2. Three results (and nothing else)

| | Question | Claim it supports |
|---|---|---|
| R1 | Does the fixed penalty cap the compliance price in the 2040s, and how large is the abatement gap (Mt CO2eq), for low/central/high e-fuel costs? Does indexing the penalty close it? | (c) penalty design |
| R2 | Does the escalation factor 1 + (n−1)/10 work, when n counts consecutive penalty years *per ship*? Hypothesis: ships rotate who pays, so escalation rarely bites; it binds only when the fleet's shortfall is large relative to the ships that can buy compliance. Reform tested: count penalty years cumulatively (no reset). | (a) ship-level decisions, (c) |
| R3 | What does ship-bound banking cost ahead of the 2040 step, compared with a transferable (company-level) bank, with and without fuel-price volatility? | (b) flexibility rules |

Context paragraph only (no experiments of its own): 2025 calibration and validation; before 2040
the flexibility rules hardly matter and pooling is the main source of savings (spec 15, 18).

**Cut from the paper:** pooling insurance-vs-trade split, rule ladder R1–R3, LNG windfall,
India-style price-linked penalty (kept only as a "no ceiling" bound; India goes to Paper 2),
RFNBO subtarget (mentioned, off), EUA sensitivity.

## 3. Model

**Layer 1, ship level** (deterministic common prices): 14 ship types × cost classes; energy-use
shocks from MRV; DP over own bank, borrowed amount and penalty count n; yearly market clearing for
two prices: the pool price and the renewable-fuel price. Answers R1, R2, deterministic R3.

**Layer 2, fleet storage layer** (aggregate bank state, common biofuel-cost shock): answers R3
under volatility and gives the probability that the penalty binds.

Compliance options, priced per tonne CO2eq abated:
- biofuel, premium c · (Q_t/Q̄_t)^(1/ε) per GJ, 0.0698 t/GJ; Q̄_t = calibrated volume to 2035,
  then grows to 2× the 2035 volume by 2050 (central);
- e-fuel (RFNBO), delivered price minus VLSFO price minus ETS saving, per 0.0815 t/GJ; reward
  factor 2 to 2033 (Art. 5(1));
- penalty: nominal €2,400 per t VLSFO-eq (≈ €640/t CO2eq in 2025), real value falls 2%/yr
  (inflation) unless indexed; × 1 + (n−1)/10 for consecutive penalty years (Art. 23(2)).

Renewable share b ∈ {0, 0.1, …, 1.0}. Horizon 2025–2050, run-out years 2051–2055 at the 2050 limit
(not reported). Real 2025 euros, 8% real discount rate.

## 4. Parameters

| Parameter | Value | Source |
|---|---|---|
| Limits | 89.34 (2025–29), 85.69, 77.94, 62.90, 34.64, 18.23 g/MJ | Reg. 2023/1805 Art. 4(2) |
| Penalty, escalation, borrowing, pooling, RFNBO factor | as regulation | Arts. 5, 20, 21, 23, Annex IV |
| ETS share; EUA | 0.7 (2025), 1.0 after; €74.35 (2025), €80 real after | Dir. 2023/959; ICAP |
| Inflation | 2%/yr | ECB target |
| Fleet energy | 1,271 PJ/yr, flat | MRV panel |
| Types, intensities, shock sds, exit hazards | 14 types; sd 0.35–0.58; hazards 0.09–0.29 | MRV panel |
| Biofuel premium, cost spread, pool fee | €22.4/GJ; 0.10; €2,300 | calibrated: 2025 price €208, 92% pooled |
| Biofuel ε | 2 (1, 4 in layer 2) | Irwin (2013) |
| Biofuel growth after 2035 | 2× by 2050 (1×, 3× robustness) | EMSA/CE Delft (2022); COM(2025) 664 |
| Biofuel shock (layer 2) | σ 0.45, ρ 0.6 (0.30, 0.55) | Rotterdam B30 premium |
| VLSFO | €10.2/GJ | MMMC (2026), implied |
| E-fuel delivered cost | low 45→30, central 60→45, high 80→70 €/GJ (2030→2050) | IRENA (2021); Methanol Institute (2023); MMMC via Splash247 (2026); IEA via Green Fuel Journal (2026) |
| E-fuel intensity | 10 g/MJ | assumption (RED III ≥70% saving) |

## 5. Experiments (complete list)

Layer 1 equilibria (about 1–2 h each):

| ID | Run | Count |
|---|---|---|
| E1 | Calibration check with the longer horizon (2025 fit unchanged) | 1 |
| E2 | Base: nominal penalty, per-ship escalation, ship-bound bank × e-fuel low / central / high | 3 |
| E3 | Indexed penalty × e-fuel central / high | 2 |
| E4 | Cumulative escalation × e-fuel central / high; no escalation (central) | 3 |
| E5 | Transferable bank, central | 1 |
| E6 | Robustness, central: biofuel growth 1× and 3×; 5% discount rate | 3 |

Layer 2 (seconds each): R5 vs transferable bank × σ {0, 0.30, 0.45, 0.55} × ε {1, 2, 4} ×
e-fuel {low, central, high}; probability that the penalty binds, by year.

## 6. Outcomes

Compliance price path; years and share of fleet energy in which the penalty binds; **abatement gap**
(Mt CO2eq required but paid for instead, 2040–2050); penalties paid; escalation factors actually
paid and share of penalty payers who were payers the year before; banks before 2040; PV resource
cost 2025–2050.

## 7. Validation (pass/fail set now; failures are reported, not tuned away)

| ID | Check | Pass if |
|---|---|---|
| V1 | 2025 fit | price within ±5% of €208; pooled share within 3 pp of 92% |
| V2 | Out of sample | borrowing within 2 pp of 2%; 2026 price within 15% of €170 |
| V3 | Layers agree without shock | layer-2 prices within 1% of layer 1 (years without borrowing) |
| V4 | Numerics | headline results change < 5% with doubled grids and halved smoothing; 10 seeds, 95% intervals |
| V5 | Known misfit | 3.5% penalty share in 2025: reported, not targeted |

## 8. Declared limits

No newbuild or retrofit choice; fleet energy flat; EUA exogenous; e-fuel unlimited at its scenario
cost; layer 2 is aggregate; no company structure in layer 1 (rotation is across ships through the
pool market, an upper bound on what one company can do internally).

## 9. Change log

| Date | Change | Reason |
|---|---|---|
| 30 Nov 2026 | v1 drafted (comprehensive) | — |
| 30 Nov 2026 | v2: scope cut to R1–R3, about 13 layer-1 equilibria | Niloy asked for a short, focused, high-impact paper |
| 30 Nov 2026 | E-fuel available from 2035 (not 2030) | With the RFNBO reward factor 2, unlimited e-fuel would cost less than biofuel in 2030–33 in the low case, while real capacity then is minimal; found while coding, before any result |
| 30 Nov 2026 | Per-ship renewable share capped at 30% to 2034, rising linearly to 100% by 2050 (1.17 bio-equivalent units, i.e. all e-fuel, so the 2050 limit of 18.2 g/MJ can be met) | Without a cap, a ship whose renewable cost is near the pool price jumps to 85% and sells the surplus, so supply is all-or-nothing and the market solver cannot settle; the cap stands in for engine and fuel-system upgrades (declared limit). Found while coding, before any result |
| 1 Dec 2026 | Logit smoothing (same 0.05 €/GJ scale as bank-vs-sell) on the buy / pay / borrow choice | Where the penalty nearly binds, ships with no penalty history are indifferent between paying and buying, so pool demand jumps and no price clears it; V4 tests sensitivity to halving the smoothing |
| 1 Dec 2026 | Referee round: yearly market-access loss (probability 0.075: ship cannot pool or buy, only bank, borrow or pay) and pool fee €100 (was €2,300), calibrated to 2025: 91.6% pooled (92%), 3.5% paying (≈ half of the 7% with no flexibility request), 1.5% borrowing (2%) | Both referees: the 3.5% misfit sits on the RQ2 mechanism. A fixed renewable-procurement cost was tried first and created no payers (ships buy from the pool instead) |
| 1 Dec 2026 | Gate 1 redefined: compare consecutive, no and cumulative escalation (penalties paid, abatement gap) in converged equilibria; repeat-payer share is descriptive only | Referee 2 M2: payer identity at the penalty kink is a selection, not a finding |
| 1 Dec 2026 | 2026 price check (€170, a May 2026 all-time low after the 2025 deadline) dropped; replaced by 2025 stability (~€200 quarterly averages, OceanScore) | Not comparable to the model's 2026 annual price |
| 1 Dec 2026 | Gate 1 result (central; 10–16% pool gap left in 2045–46): abatement gap 2040–50 is 62.3 Mt with no escalation, 48.2 Mt under the current consecutive count, 26.0 Mt under a cumulative count. RQ2 restated: escalation works partly by threat (payers rotate and the multiplier is almost never paid); the consecutive count leaves about half of the remaining gap that a cumulative count closes | Pre-registered comparison; the original "toothless" hypothesis is rejected and reported as such |
| 1 Dec 2026 | Stopping rule: a run also stops (after ≥ 12 iterations) when all markets outside 2043–47 clear and the 2040–50 abatement gap has changed < 1% over three iterations (renewable market within 10%) | Residual 2044–46 gaps reflect step supply; outcomes move ±1.3 Mt across a ±3% price band spanning the step (Gate 1 check); halves compute |
| 1 Dec 2026 | Round-2 checks added: escalation trio under the fixed non-pooling set; smoothing ×0.5 and ×2; 10 cost classes; recalibration to 2.1% (θ = 0.039) and 4.2% (θ = 0.108) paying. 5% is not reachable: ships without pool access borrow instead | Referee round 2 (selection, convergence, calibration range, friction dependence) |
| 30 Nov 2026 | Biofuel reference volume to 2035 frozen in data/raw/market/bio_supply_anchor.csv | Makes the supply curve reproducible without re-running the old 2039 model |

## References for new inputs

Regulation (EU) 2023/1805, OJ L 234, 22.9.2023 · Irwin (2013) farmdoc daily 3:197 · IRENA (2021)
A pathway to decarbonise the shipping sector by 2050 · Methanol Institute (2023) Marine Methanol ·
Splash247 (2026) on an MMMC fuel-cost study · Green Fuel Journal (2026) on IEA cost estimates ·
CE Delft for EMSA (2022) Update on potential of biofuels in shipping · European Commission
COM(2025) 664 final.
