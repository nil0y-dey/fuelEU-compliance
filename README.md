# Inflation and FuelEU Maritime compliance after 2040

Code, data and results for the paper

> N. Dey, *When paying becomes as cheap as complying: inflation and FuelEU Maritime compliance after 2040*.

FuelEU Maritime (Regulation (EU) 2023/1805) requires ships to lower the greenhouse gas intensity of their
energy until 2050. Ships that miss the limit pay a penalty that is fixed in nominal euros. This repository
contains a market model of the 13,466 ships covered by the regulation. It is used to study two questions:

1. Does the price of compliance reach the penalty after 2040, how much of the required abatement is then
   lost, and would indexing the penalty to inflation prevent this?
2. How much does the escalation of the penalty help, and would it work better if penalty years were counted
   without a restart?

Author: Niloy Dey, Department of Industrial and Production Engineering, Shahjalal University of Science and
Technology, Bangladesh (ORCID [0009-0002-8781-9408](https://orcid.org/0009-0002-8781-9408)).

## Contents

| Path | Contents |
|---|---|
| `notebooks/results.ipynb` | Every table, figure and number of the paper, computed from `results/` |
| `results/` | Outcomes of the fleet by year for each scenario (`fleet_<scenario>.csv`), one row of main outcomes per scenario (`summary.csv`), and two checks of the base case (`check_calibration.csv`, `check_seeds.csv`) |
| `results/figures/` | Figures 1–5 of the paper (PDF) |
| `src/data_process.py`, `src/calibrate_shocks.py` | Prepare the emission reports and estimate how much the energy use of ships varies |
| `src/model/` | The model: parameters (`params.py`), decisions of a ship (`ship_dp.py`, and a compiled version in `ship_dp_fast.py`), supply of renewable fuel (`renewables.py`), market equilibrium (`market.py`) |
| `src/experiments/` | The scenarios (`run_scenarios.py`) and the checks (`check_results.py`, `check_calibration.py`) |
| `src/paper_figures.py` | Draws the figures |
| `tests/` | Tests of the FuelEU rules in the model and of the compiled version |
| `data/raw/` | Source data; `data/README.md` lists the sources |
| `docs/model.md` | Where to find each part of the paper's model in the code, and the numerical settings |

## Reproduce the paper

The results were computed with Python 3.13 and the package versions in `requirements.txt` (Python 3.12 or later is
needed for these versions).

```bash
pip install -r requirements.txt
python src/data_process.py               # prepares the emission reports, about 1 minute
python src/calibrate_shocks.py           # yearly variation of energy use
python -m pytest -q tests                # tests, about 1 minute
jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb    # tables and figures
```

The notebook uses the stored results, so the scenarios do not have to be solved again. To check that the code
gives the stored results, simulate the fleet once at the stored prices of each scenario:

```bash
python -m src.experiments.check_results          # all scenarios, about 20 seconds each on two cores
python -m src.experiments.check_results base     # one scenario
```

To solve a scenario from the beginning, delete its file `results/fleet_<scenario>.csv` first:

```bash
python -m src.experiments.run_scenarios --list   # names of the scenarios
python -m src.experiments.run_scenarios base     # a few minutes per scenario; run base first
python -m src.experiments.run_scenarios --all
python -m src.experiments.check_calibration      # Tables B.1 (last row) and B.3
```

An interrupted run continues from `results/.checkpoints/`. The markets balance only approximately, so a new
solution can differ from the stored one by a few percent. For example, the abatement gap of the base case is
47.3 Mt instead of 45.7 Mt when it is solved from other starting prices (scenario `check_start`, Table B.1).

## Scenarios

| Name | Change from the base case | In the paper |
|---|---|---|
| `base` | none | Tables 3–5 |
| `efuel_low`, `efuel_high` | cost of e-fuel | Table 3 |
| `indexed`, `indexed_efuel_high` | penalty indexed to inflation | Table 3 |
| `inflation1`, `inflation3` | inflation of 1% or 3% | Fig. 4 |
| `ets40`, `ets160` | EU ETS price of €40 or €160 in 2050; with `_inflation1`, `_inflation3` or `_indexed` for combinations | Fig. 4 |
| `no_escalation`, `cumulative` | escalation rule | Table 4 |
| `access039`, `access108`, `access_fixed` | ships without access to a pool; with `_no_escalation` or `_cumulative` for the other rules | Table 4 |
| `biofuel_flat`, `biofuel_triple` | supply of biofuel in 2050 relative to 2035 | Table 5 |
| `conversion2045`, `conversion2055` | year from which ships can run entirely on e-fuel | Table 5 |
| `efuel_quota` | at least 2% e-fuel for each ship from 2034 (Art. 5(3)) | Table 5 |
| `elasticity1`, `elasticity4` | supply elasticity of biofuel | Table 5 |
| `spread05`, `spread15` | cost differences between ships | Table 5 |
| `lng_double` | twice as many LNG ships, same total number of ships; with `_indexed` or `_cumulative` for the other rules | Table 5, Section 5.5 |
| `discount5`, `no_margin` | discount rate; margin for buyers | Table 5 |
| `efuel_limited` | limited supply of e-fuel | Appendix B |
| `check_...` | numerical settings | Table B.1 |
| `fuels_...` | separate markets for biofuel and e-fuel | Table B.2 |

## Earlier version

Releases up to v1.3 ([Zenodo](https://doi.org/10.5281/zenodo.24835938)) belong to an earlier version of the
paper. They contain the original analysis plan, an additional model of the bank of the whole fleet that is no
longer part of the paper, and results with 12 instead of 15 values for the renewable share.
