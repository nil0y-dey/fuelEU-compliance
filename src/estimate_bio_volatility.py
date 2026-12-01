"""Rough estimate of biofuel-premium volatility (sigma for src/model/bio_shock.py).

Run from the repository root:  python src/estimate_bio_volatility.py
Reads data/raw/market/biofuel_premium_points.csv: Rotterdam B30-over-VLSFO premium points from
public reports (one half-month average, one annual average, weekly snapshots). Takes the mean per
year, computes year-on-year log changes, and converts their sd into the stationary sd of log
premium for an AR(1) with persistence rho: sd(dlog) = sigma * sqrt(2 (1 - rho)).
Caveat: few points on mixed bases (rebated/unrebated blends, snapshots vs averages), which inflates
the variance; treat as a range, not a point estimate. A proper weekly series (e.g. compiled from
ENGINE's weekly Biofuel Bunker Snapshot, 2023 onwards) would sharpen it.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    d = pd.read_csv(ROOT / "data" / "raw" / "market" / "biofuel_premium_points.csv")
    y = d.groupby("year").b30_premium_usd_per_t.mean()
    dl = np.log(y).diff().dropna()
    sd = dl.std(ddof=1)
    print("Mean premium by year (USD/t B30 over VLSFO):"); print(y.round(0).to_string())
    print("\nYear-on-year log changes:"); print(dl.round(3).to_string())
    print(f"\nsd of log changes: {sd:.3f}  (n = {len(dl)})")
    for rho in (0.3, 0.6):
        print(f"implied stationary sigma with rho = {rho}: {sd / np.sqrt(2 * (1 - rho)):.2f}")


if __name__ == "__main__":
    main()
