# The model in the code

The paper describes the model in Section 4 and gives all equations in Appendix A. This file shows where each
part is in the code and lists the numerical settings that the paper mentions only briefly.

## From the paper to the code

| Paper | Code |
|---|---|
| Limit G_t (Table A.1) | `params.limits`, from `data/raw/regulation/fueleu_limits.csv` |
| Penalty, Eqs. (2) and (A.3) | `params.penalty_per_t`, `ShipDP.penalty` |
| Maximum renewable share b̄_t | `params.b_max_path` |
| EU ETS price | `params.ets_price_path` |
| Rules that can be switched (escalation, cumulative count, indexing) | `params.Rules` |
| Prices and settings that a ship faces | `params.Market` |
| Ship types, yearly probability of leaving EU trade | `params.ship_types` |
| Fleet with more LNG ships (Section 5.5) | `market.fleet_types` |
| Cost classes | `market.cost_classes`, `market.fleet_classes` |
| Fuel cost and allowances, Eq. (A.2) | `ShipDP.fuel_costs` |
| Settlement of the balance after energy use is known | `ShipDP.stage` |
| Choice of the renewable share, Eq. (A.4) | `ShipDP.q_values`, `ShipDP.choose_b` |
| Backward solution and simulation of ships | `ShipDP.solve`, `ShipDP.simulate` |
| Supply of biofuel | `renewables.bio_reference`, `RenewableMarket.q_supply` |
| Price of e-fuel relative to biofuel, Eq. (A.5) | `renewables.efuel_mult` |
| Market equilibrium and stopping rule | `market.solve_equilibrium` |
| Abatement gap, Eq. (A.6) | `gap_t` and `bio_abate_t` in `results/fleet_<scenario>.csv`; `run_scenarios.summarise` |

`ship_dp.py` is the readable version of the ship model and the reference for the tests. `ship_dp_fast.py`
solves the same equations with compiled code and is used for the scenarios.

## One or two markets for renewable fuel

In the main version, all renewable fuel is counted in units of abatement and has one price per unit, which cannot
rise above the price of e-fuel. This is accurate until 2049, when every renewable share that ships can choose is at
most 1 and can be reached with either fuel. In 2050 a ship can choose b = 1.17, which needs e-fuel only, while other
ships may still use cheaper biofuel. The scenarios `fuels_...` use separate markets: a ship with b = 1.17 pays the
price of e-fuel (`Market.efuel_mult`), and only the other ships buy in the market in which biofuel has to clear.
Table B.2 of the paper compares the two versions.

## Symbols

| Paper | Code | Meaning |
|---|---|---|
| b | `b`, `B_GRID` | renewable share, measured by the abatement that it gives (1 = entirely biofuel, 1.17 = entirely e-fuel) |
| B, A, m | `B`, `A`, `n` | bank, amount borrowed in the year before, penalty years counted before the current year |
| p_t, φ | `pool_price`, `phi` | pool price, margin for buyers |
| μ_t | `ren_mult` | price premium of renewable fuel relative to 2025 |
| γ_i | `c_bio` | premium that a ship pays for renewable fuel at the prices of 2025 |
| h_i | `exit_hazard` | yearly probability of leaving EU trade |
| λ | `logit_b`, `logit_bank` | scale of the random costs of the options |

## Numerical settings

- 14 ship types × 5 cost classes = 70 classes, and 400 simulated ships per class.
- Bank: 18 grid points. Borrowed amount: 10 grid points. Penalty count: 0 to 10.
- Expectation over energy use: Gauss–Hermite quadrature with 7 nodes.
- Renewable share: 15 values (`params.B_GRID`). With 12 values (`B_GRID_12`), the largest share that ships can
  choose in 2045–2046 is 0.80, just below the 0.815 that a ship on fuel oil needs to meet the limit of 2045.
  The 15 values close this gap. The scenario `check_shares12` shows the effect.
- With three instead of five cost classes, the abatement gap is about 20% smaller, because fewer classes
  represent the ships with the highest costs less well. Three classes are therefore not used.
- The prices of all years are adjusted together. If the imbalance of a year changes its sign, the step for this
  year is halved. When the price of renewable fuel changes, the pool price moves with the cost of abatement
  before it is corrected by its own imbalance.
- The model runs to 2055. The environment variable `FUELEU_HORIZON_END=2060` extends it; the scenario
  `check_horizon2060` sets it automatically.

## Columns of the result files

`results/fleet_<scenario>.csv` has one row per year. Amounts are sums over the fleet, and costs are in 2025
euros and not discounted.

| Column | Meaning |
|---|---|
| `price`, `ren_mult` | pool price (€/t CO2eq); price premium of renewable fuel relative to 2025 |
| `supply_t`, `demand_t`, `gap` | surplus offered and demanded in pools (t); imbalance (difference divided by the sum) |
| `ren_gap` | imbalance of the renewable fuel market (logarithm of demand over supply) |
| `mean_bio_share` | average renewable share |
| `share_in_pool`, `share_pay`, `share_borrow` | shares of ships that use a pool, pay the penalty, borrow |
| `fleet_bank_t`, `borrow_t` | surplus in the bank at the end of the year, borrowed amount (t) |
| `cost_bio`, `cost_ets`, `cost_fee`, `cost_pool_net`, `cost_penalty` | renewable fuel, EU ETS allowances, fees for pools, net payments for pools (the margins), penalties |
| `cost_intermediation` | margins paid by buyers, part of `cost_pool_net` |
| `energy_GJ`, `bio_GJ` | energy use; renewable fuel in biofuel-equivalent energy, without a compulsory e-fuel share |
| `bio_abate_t` | abatement by renewable fuel (t CO2eq) |
| `gap_t` | deficits for which ships pay the penalty (t CO2eq): the abatement gap of the year |
| `payer_repeat`, `payer_earlier` | ships that pay and also paid in the year before; ships that pay and also paid in any earlier year |
| `bought_after_penalty_t` | surplus bought by ships that paid the penalty in the year before (t) |
| `escal_paid` | sum of the escalation factors of the ships that pay |

`results/summary.csv` has one row per scenario. `gap_Mt_2040_50` and `gap_share_2040_50` are the abatement gap in Mt
CO2eq and as a share of the required abatement, `pv_...` are present values in billion euros, `max_..._imbalance`
are the largest imbalances of the two markets, and `rounds` is the number of rounds until the calculation stopped.
