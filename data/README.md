# Data sources

Raw files are kept exactly as downloaded. Record every new file here: source, URL, version, date.

## `raw/mrv/` — EU MRV public emission reports, 2018–2025

- **Source:** European Maritime Safety Agency, THETIS-MRV, "Publication of information" (Regulation (EU) 2015/757)
- **URL:** https://mrv.emsa.europa.eu/#public/emission-report
- **How to download:** open the page → "Public Emission Reports" table → one Excel file per reporting period → download each year.
- **Files:** the file name holds year, version and generation date (e.g. `2025-v100-28112026` = 2025 data, version 100, generated 28 Nov 2026). EMSA updates files; keep the version in the name.
- **Notes:** header is on row 3 (`pandas.read_excel(..., header=2)`). The 2025 file has sheets "2025 Full ERs" and "2025 Partial ERs". No fuel-type column.
- **Downloaded:** 29 Nov 2026.

## `raw/india/` — India CCTS obligated entities (counterfactual parameters; Paper 2)

- **Source:** Gazette of India, Extraordinary, Part II, Sec. 3(i), Ministry of Environment, Forest and Climate Change
- **URL:** https://egazette.gov.in (search "Greenhouse Gases Emission Intensity Target")
- **Files:**
  - `GSR_739E_2025-10-08_266804.pdf` — Greenhouse Gases Emission Intensity Target Rules, 2025
  - `GSR_25E_2026-01-13_269375.pdf` — amendment, 13 Jan 2026
  - `GSR_794E_2026-09-07_276352.pdf` — amendment, 7 Sep 2026
- `india_ccts_obligated_entities.csv/.xlsx` — 489 plants extracted by `src/build_india_ccts.py`.
- **Downloaded:** 29 Nov 2026.

## `raw/regulation/` — legal texts and rule parameters

| File | Content | Source |
|---|---|---|
| `FuelEU_Regulation_2023-1805.pdf` | Regulation (EU) 2023/1805, OJ L 234, 22.9.2023 | https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32023R1805 |
| `EU_ETS_Directive_2023-959.pdf` | Directive (EU) 2023/959 (ETS incl. shipping) | https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32023L0959 |
| `fueleu_limits.csv` | GHG intensity limit by year (Art. 4(2)) | transcribed from the Regulation |
| `fueleu_rules.csv` | Penalty, escalation, banking, borrowing, pooling and ETS phase-in parameters with article references | transcribed from the Regulation and Directive |
| `fueleu_annexII_default_factors.csv` | Default LCV, WtT and TtW factors for HFO, LFO, MGO and fossil LNG by engine type (Annex II) | transcribed from the Regulation |

Check: with GWP 25 (CH4) and 298 (N2O) these factors give well-to-wake intensities of 91.74 (HFO),
91.39 (LFO), 90.77 (MGO) and 76.1–89.2 gCO2eq/MJ (LNG, by engine type). PDFs downloaded 30 Nov 2026.

## `raw/market/` — market and outcome data (collected 30 Nov 2026)

| File | Content | Main source |
|---|---|---|
| `fueleu_first_year_outcomes.csv` | 2025 shares pooling (92%), borrowing (2%), no request (7%); pool price 208 EUR/tCO2eq average, 170 low in May 2026; 3.22 MtCO2eq required reduction | Maersk Mc-Kinney Moller Center (8 Jul 2026, corrected 14 Jul); European Commission data via Skuld |
| `eua_prices.csv` | EU ETS allowance annual average price 2023–2025 | EEA ETC-CM ETS Report 2025; ICAP |
| `fuel_prices_2025.csv` | 2025 average B30 and bio-LNG prices, premia and abatement cost; implied VLSFO and LNG | Maersk Mc-Kinney Moller Center (2026) |
| `fx_rates.csv` | USD/EUR 2025 (implied) | ICAP |

Each row carries its source URL and access date.

**Still to collect:** a direct VLSFO/MGO/LNG price series (2024–2026), the ECB USD/EUR annual
rate, the 2026 EUA average once the year closes, and the European Commission's FuelEU 2025 report
when published.
