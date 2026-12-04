# Analysis plan

Research design for the paper *When the penalty sets the price: FuelEU Maritime after 2040*. The
plan was fixed before the 2025–2050 runs (version 2, 30 November 2026); every later change is listed
in section 8 with its reason, and every planned result is reported, including null results and failed
checks. The model is described in `docs/model.md`.

## 1. Questions

From 2040 the FuelEU limit falls faster than low-cost biofuel supply can follow. Ships then choose
between e-fuels and the penalty, a fixed nominal €2,400 per tonne of VLSFO-equivalent energy.

| | Question |
|---|---|
| RQ1 | Does the penalty cap the compliance price in the 2040s, and how much required abatement is paid for instead (the abatement gap, Mt CO2eq, 2040–2050), for low, central and high e-fuel costs? Does indexing the penalty to inflation change this? |
| RQ2 | How much does the escalation factor (Art. 23(2)), which counts consecutive penalty years per ship, reduce the abatement gap, compared with no escalation and with a count of penalty years without reset? |
| RQ3 | What does ship-bound banking cost ahead of the 2040 and 2045 steps, compared with a transferable bank, with and without fuel-price volatility? |

## 2. Outcomes

Pool price path; abatement gap 2040–2050 (Mt and share of required abatement), with and without
2043–2047; share of ships paying the penalty; escalation multiplier actually paid and share of payers
who paid the year before; fleet bank in 2039 and 2044; present value of compliance cost and of
penalties, 2025–2050.

## 3. Experiments

Layer 1 (`src/experiments/run_2050.py`; names as in the code):

| Group | Experiments |
|---|---|
| Base | `base_central`, `base_low`, `base_high` |
| Penalty indexed (RQ1) | `indexed_central`, `indexed_high` |
| Escalation (RQ2) | `noescalation_central`, `cumulative_central`, `cumulative_high` |
| Escalation, fixed set of non-pooling ships (RQ2) | `fixedaccess_base_central`, `fixedaccess_noescalation_central`, `fixedaccess_cumulative_central` |
| Escalation, calibration range (RQ2) | `pay2_base_central`, `pay2_cumulative_central`, `pay4_base_central`, `pay4_cumulative_central` |
| Transferable bank (RQ3) | layer 2 (below); `transferable_central` is defined but does not clear (section 8) |
| Supply and capability | `efuelcap_central`, `capslow_central`, `capfast_central`, `bio1x_central`, `bio3x_central`, `rfnbo_central` |
| Discount rate | `discount5_central` |
| Numerics | `classes7_base_central`, `classes7_cumulative_central`, `smooth05_base_central`, `smooth05_cumulative_central`, `smooth2_base_central` |

Layer 2 (`src/model/storage_market.py`): ship-bound, transferable and flexible banks × shock s.d.
{0, 0.30, 0.45, 0.55} × supply elasticity {1, 2, 4}; exit hazard 0.18 (energy-weighted mean of the
layer-1 types) and 0.09 (lowest group).

## 4. Parameters

| Parameter | Value | Source |
|---|---|---|
| Limits | 89.34, 85.69, 77.94, 62.90, 34.64, 18.23 g/MJ (2025, 2030, …, 2050) | FuelEU Art. 4(2) |
| Penalty, escalation, borrowing, pooling, RFNBO factor | as in the regulation | FuelEU Arts. 5, 20, 21, 23, Annex IV |
| ETS share; EUA | 0.70 (2025), 1.00 after; €74.35 (2025), €80 real after | ETS Directive; ICAP |
| Inflation | 2%/yr | ECB target |
| Ship types, energy shocks, exit hazards | 14 types; s.d. 0.35–0.58; hazards 0.09–0.29 | MRV data 2018–2025 |
| Biofuel premium; cost spread; pool fee; access loss | €22.4/GJ; 0.10; €100; 0.075 | calibrated to 2025 (`docs/model.md` §6) |
| Biofuel supply elasticity | 2 (1 and 4 in layer 2) | Irwin (2013) |
| Biofuel volume after 2035 | 2× the 2035 volume by 2050 (1×, 3×) | CE Delft for EMSA (2022); European Commission (2025) |
| Biofuel shock (layer 2) | s.d. 0.45, persistence 0.6 (s.d. 0.30, 0.55) | Rotterdam B30 premiums |
| VLSFO | €10.2/GJ | MMMC (2026) |
| E-fuel delivered cost | 45→30, 60→45, 80→70 €/GJ (2030→2050) | IRENA (2021); Methanol Institute (2023); MMMC (2026); IEA (2026) |
| E-fuel intensity | 10 g/MJ | RED III minimum saving of 70% |
| Discount rate | 8% real (5%) | assumption |

## 5. Validation

| ID | Check | Pass if |
|---|---|---|
| V1 | 2025 fit | price within ±5% of €208; pooled share within 3 pp of 92%; paying share within 1 pp of 3.5% |
| V2 | Borrowing (not fitted) | 2025 borrowing share within 2 pp of 2% |
| V3 | Layers agree without shock | layer-2 prices within 1% of layer 1 in years without borrowing |
| V4 | Numerics | headline outcomes (abatement gap, 2045 price) change < 5% with 7 cost classes per type and with logit scales ×0.5 and ×2; Monte Carlo 95% interval reported |
| V5 | Market clearing | markets outside 2043–2047 clear within 3%; the residual gap in 2043–2047 and its effect on outcomes are reported |

## 6. Declared limits

No newbuild or retrofit choice beyond the per-ship cap on the renewable share; fleet energy flat;
EUA price exogenous; e-fuel unlimited at its scenario cost except in `efuelcap_central`; layer 2 is
aggregate; ships within a company do not coordinate beyond the pool market.

## 7. Reproduction

`README.md` lists the commands. Each summary file records the SHA-256 fingerprint of the code that
produced it (`code_version`).

## 8. Changes after the plan was fixed

| Date | Change | Reason |
|---|---|---|
| 30 Nov 2026 | E-fuel available from 2035, not 2030 | With the RFNBO reward factor of 2, unlimited e-fuel would undercut biofuel in 2030–2033 in the low-cost case, while capacity then is minimal. Made before any result |
| 30 Nov 2026 | Per-ship renewable share capped at 0.30 to 2034, rising to 1.17 (100% e-fuel) by 2050; 2045 and 2055 as scenarios | Without a cap a class near the pool price jumps to a high share and sells the surplus, so pool supply is all-or-nothing; the cap represents engine and fuel-system conversion. Made before any result |
| 1 Dec 2026 | Logit smoothing on buy / pay / borrow (same scale as bank versus sell) | Where the penalty nearly binds, ships are indifferent between paying and buying, so pool demand jumps and no price clears it. Checked by V4 |
| 1 Dec 2026 | Yearly loss of pool access (θ = 0.075) and pool fee €100 (was €2,300), calibrated to 92% pooled and 3.5% paying in 2025 | The 2025 paying share was not matched, and it is the population on which escalation acts. A fixed cost of renewable procurement was tried first and produced no payers |
| 1 Dec 2026 | Calibration range for the paying share (2.1%, 4.2%) and a fixed set of non-pooling ships added to RQ2 | The 2025 paying share is inferred, not observed |
| 1 Dec 2026 | RQ2 tested by comparing the abatement gap under consecutive, no and cumulative escalation; the repeat-payer share is descriptive only | Which ships pay at the margin is a selection, not an outcome |
| 1 Dec 2026 | RQ2 restated. The planned hypothesis was that ships rotate who pays, so escalation rarely bites. In the first comparison (development version, central e-fuel) the 2040–2050 gap was 62.3, 48.2 and 26.0 Mt under no, consecutive and cumulative escalation | The hypothesis is rejected and reported as such |
| 1 Dec 2026 | 2026 price check (€170) dropped from V2 | It was a single low quote after the 2025 deadline, not comparable to an annual price |
| 1 Dec 2026 | Stopping rule for 2043–2047 (`docs/model.md` §5) | Supply moves in steps in these years. In the development runs outcomes moved ±1.3 Mt across a ±3% price band spanning the step |
| 1 Dec 2026 | Biofuel reference volume to 2035 computed from the 2025 MRV fleet's net requirement | Traceable to data; the earlier values came from a 2025–2039 model run and differ by less than 3% |
| 1 Dec 2026 | Layer 2 re-based on the 2025–2050 base equilibrium: same horizon as layer 1 (2025–2055), e-fuel premium as a ceiling, penalty at least the layer-1 price; exit hazard 0.18 (energy-weighted mean of the layer-1 types) instead of 0.15, with 0.09 kept | The layer was built on the earlier 2025–2039 model. With 0.09 the layer banks ahead of the 2040 and 2045 steps while layer 1, whose hazards are 0.09–0.29, does not, so the two layers would not describe the same fleet. A first version that stopped in 2044 and valued the bank entering 2045 at a fixed price let the bank grow without limit (over 250 Mt) and was replaced before any result was used |
| 2 Dec 2026 | `capslow_central` (full e-fuel capability only by 2055) stopped after 10 iterations (log in `results/logs/`) and reported as a corner case | With the per-ship cap below what the 2048–2054 limits require, no ship has a surplus in those years, so the pool is empty; demand from ships facing escalated penalties stays positive at the solver's price bound (twice the real penalty), and the market cannot clear. In this case every deficit beyond borrowing is paid as penalty |
| 2 Dec 2026 | RQ3 answered by layer 2 alone, with the no-shock case as the deterministic comparison; the layer-1 run `transferable_central` was stopped after 10 iterations (log in `results/logs/`) | With a bank that is never lost, ships arbitrage across years, so each year's pool supply depends on price ratios between years and the year-by-year price adjustment oscillated (gaps of 60–90% in 2026–2046). Layer 2 has the aggregate bank as its state and is built for this comparison |
| 1 Dec 2026 | Fewer cost classes (3 per type, 200 ships) tested to save computing time and rejected; main runs keep 5 classes and 400 ships, with 7 classes as the check (V4) | With 3 classes the 2040–2050 gap in the base case was 36.6 Mt against 43.9 Mt with 5 classes at the same prices, and the 2025 paying share fell from 3.5% to 2.6% |
| 1 Dec 2026 | Experiments other than the base start from the base equilibrium with a first step of 0.25 (was 0.5) | With 0.5 the first iterations overshot the 2045 price by up to 50% |
| 3 Dec 2026 | Added after two pre-submission reviews: inflation of 1% and 3% (`infl1_`, `infl3_`), no escalation with 2.1% and 4.6% of ships paying (`pay2_noescalation_`, `pay4_noescalation_`), run-out years to 2060 for the base, indexed and cumulative cases (`h2060_`), and `calibration_check.py` | The reviewers asked how the gap depends on inflation, for the missing cells of the escalation table, whether the end of the horizon affects 2040–2050, and how each calibrated parameter moves the targets. The code change adds the horizon switch and the experiments; earlier results are unchanged (base case re-simulated at its equilibrium prices with the new code: largest relative difference 4e-15) |
| 3 Dec 2026 | Grid check (`grid_check.py`, `grid15_` runs): three more renewable shares (0.85, 0.90, 0.95) for the base, cumulative, indexed and no-escalation cases; the main runs keep the 12-point grid | Found while explaining 2045-2046 for a reviewer: with the conversion cap, the largest share on the main grid in 2045-2046 is 0.80, just below the 0.815 that a ship on fuel oil needs to meet the 2045 limit alone. At the base-case prices the finer grid leaves the 2040-2050 gap almost unchanged (46.0 against 46.8 Mt) but moves surplus into 2046. In equilibrium the largest imbalance in 2040-2050 falls from 14% to 3% (base case), the gaps change by -8% to +8% (less than 5% without 2043-2047), and the comparisons between rules move by up to five points: indexing removes 84% (86%), the cumulative count 50% (47%) of the FuelEU gap, the FuelEU rule 16% (21%) of the no-escalation gap, each within the bounds for the remaining imbalances |
| 4 Dec 2026 | `infl3_base_central` written from its last checkpoint (`finish_run.py`, fingerprint `+finish_run`) after two restarts of the machine stopped it at 37 iterations | It stopped just short of the stopping rule (pool markets outside 2043–2047 within 3.1%, renewable markets within 11%). Bounded as in Table B.2 of the results notebook, its 2040–2050 gap lies between 130.9 and 133.9 Mt (reported 133.2), so the remaining imbalances do not change the result |

## References

CE Delft (2022) *Update on potential of biofuels in shipping*, for EMSA. · European Commission (2025)
COM(2025) 664 final. · IEA (2026) cost estimates for e-fuels, via Green Fuel Journal. · IRENA (2021)
*A pathway to decarbonise the shipping sector by 2050*. · Irwin, S. (2013) farmdoc daily 3:197. ·
Methanol Institute (2023) *Marine Methanol*. · MMMC (2026) fuel-cost study, via Splash247. ·
Regulation (EU) 2023/1805, OJ L 234, 22.9.2023.
