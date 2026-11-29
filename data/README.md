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

## `raw/regulation/` — legal texts (Official Journal of the EU, downloaded 30 Nov 2026)

| File | URL |
|---|---|
| `FuelEU_Regulation_2023-1805.pdf` | https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32023R1805 |
| `EU_ETS_Directive_2023-959.pdf` | https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=CELEX:32023L0959 |

## `raw/market/` — market and outcome data (to add)

| Item | Source | Status |
|---|---|---|
| FuelEU first-year outcomes (pooling/borrowing shares, pool prices) | Mærsk Mc-Kinney Møller Center: https://www.zerocarbonshipping.com/news/countdown-what-did-we-learn-from-the-first-year-of-fueleu | save as PDF |
| EU ETS allowance (EUA) prices | to be chosen | pending |
| Marine fuel price spreads (VLSFO, LNG, bio-blends) | to be chosen | pending |
