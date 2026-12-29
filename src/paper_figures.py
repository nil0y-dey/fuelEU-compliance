"""Figures 1-5 of the paper, drawn from the files in results/.

Usage, from the repository root:
    python -m src.paper_figures [output folder]       # default: results/figures
"""
from functools import lru_cache
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from src.model.market import fleet_classes
from src.model.params import YEARS, Market, ets_price_path, limits
from src.model.renewables import C_BIO, R_BIO, abatement_cost_per_t, efuel_mult, ets_saving

RES = Path(__file__).resolve().parents[1] / "results"

SMALL = 9
STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10, "legend.fontsize": SMALL,
         "legend.title_fontsize": SMALL, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "axes.spines.top": False, "axes.spines.right": False,
         "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 400, "pdf.fonttype": 42}
BLUE, DARK, LIGHT, GREEN, ORANGE, GREY = "#1f4e9c", "#08306b", "#4a90c2", "#1b7f5f", "#c8500a", "#6b6b6b"
REPORTED = np.arange(2025, 2051)
LATE = np.arange(2040, 2051)


def fleet(name):
    return pd.read_csv(RES / f"fleet_{name}.csv").set_index("year")


def summary():
    return pd.read_csv(RES / "summary.csv").set_index("scenario")


def penalty(years, inflation=0.02, g=91.5):
    """Penalty per t CO2eq at intensity g without escalation, in 2025 euros."""
    return 2400e6 / (41000 * g) / (1 + inflation) ** (np.asarray(years) - 2025.0)


@lru_cache
def class_premiums():
    """Premium for renewable fuel in 2025 (euros per GJ) by cost class, average over ship types."""
    classes = pd.DataFrame([{"rank": int(st.name[-1]), "premium": st.c_bio, "ships": w}
                            for st, w in fleet_classes(Market())])
    return classes.groupby("rank").apply(lambda d: np.average(d.premium, weights=d.ships), include_groups=False)


def efuel_cost_by_class(year, ets_2050=80.0, efuel="central"):
    """Cost of abating one t CO2eq with e-fuel for the five cost classes (average over ship types)."""
    ets = ets_price_path(ets_2050)
    t = year - YEARS[0]
    return (class_premiums() * efuel_mult(efuel, ets)[t] - ets_saving(ets)[t]) / R_BIO


def _letter(ax, s, x=-0.17):
    ax.text(x, 1.05, s, transform=ax.transAxes, fontsize=11, fontweight="bold")


def figure1():
    """The limit and the real value of the penalty."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.36})
    G = limits(REPORTED)
    a.step(np.append(REPORTED, 2053), np.append(G, G[-1]), where="post", color=BLUE, lw=1.8)
    for year, label in [(2025, "−2%"), (2030, "−6%"), (2035, "−14.5%"), (2040, "−31%"), (2045, "−62%"), (2050, "−80%")]:
        a.text(year + 0.2, G[year - 2025] + 2, label, fontsize=SMALL, color=BLUE)
    a.set(ylim=(0, 100), xlim=(2024.5, 2054), xlabel="Year", ylabel="Limit (g CO$_2$eq/MJ)")
    b.plot(REPORTED, np.full(26, penalty(2025)), color=GREY, lw=1.2, ls=":")
    b.plot(REPORTED, penalty(REPORTED), color="black", lw=2)
    b.text(2025.6, 653, "Penalty, nominal", fontsize=SMALL, color=GREY)
    b.text(2025.6, 490, "Penalty, real", fontsize=SMALL)
    shown = YEARS <= 2050
    from_2035 = np.arange(2035, 2051)
    classes = np.array([efuel_cost_by_class(year) for year in from_2035])
    b.fill_between(from_2035, classes[:, 0], classes[:, -1], color=BLUE, alpha=0.16, lw=0)
    b.annotate("Range\nbetween ships", (2035.4, 425), (2029.9, 345), fontsize=SMALL, color=BLUE, ha="center",
               va="center", linespacing=1.1, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7))
    for case, colour in [("low", LIGHT), ("central", BLUE), ("high", DARK)]:
        cost = abatement_cost_per_t(efuel_mult(case))[shown]
        b.plot(YEARS[shown], np.where(np.isfinite(cost), cost, np.nan), color=colour, lw=1.4, ls="--")
        b.text(2050.5, cost[-1], f"E-fuel,\n{case} cost", fontsize=SMALL, color=colour, va="center")
    b.set(ylim=(0, 800), xlim=(2025, 2050), xlabel="Year", ylabel="Euros per t CO$_2$eq")
    _letter(a, "a")
    _letter(b, "b")
    return fig


def figure2():
    """One year in the model (diagram)."""
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set(xlim=(0, 100), ylim=(0, 46))
    ax.axis("off")

    def box(x, y, w, h, title, text, colour):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=colour,
                                    ec="#555555", lw=0.8))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=10, fontweight="bold")
        ax.text(x + w / 2, y + h - 7.4, text, ha="center", va="top", fontsize=SMALL, linespacing=1.35)

    def arrow(start, end):
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#333333", shrinkA=0, shrinkB=0))

    box(0.5, 24, 28.5, 20, "1. Choose fuel", "How much renewable\nfuel to use", "#e8f0fa")
    box(35.5, 24, 29, 20, "2. Settle balance", "Surplus: sell or bank\nDeficit: buy, borrow\nor pay the penalty", "#e8f0fa")
    box(71, 24, 28.5, 20, "3. Next year", "Bank, borrowing and\npenalty count\ncarry over", "#e8f0fa")
    box(0.5, 1, 28.5, 13.5, "Fuel price", "Demand = supply", "#fbeee3")
    box(35.5, 1, 29, 13.5, "Pool price", "Sold = bought", "#fbeee3")
    arrow((29.7, 34), (34.8, 34))
    arrow((65.2, 34), (70.3, 34))
    for x in (14.75, 50):
        arrow((x - 3, 23.3), (x - 3, 15.3))
        arrow((x + 3, 15.3), (x + 3, 23.3))
    ax.text(71, 7.8, "Both prices follow from\nthe choices of all ships", fontsize=SMALL, va="center", color="#444444")
    return fig


def figure3():
    """RQ1: pool price and real penalty; abatement gap with a nominal and an indexed penalty."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"wspace": 0.32})
    a.plot(REPORTED, penalty(REPORTED), color="black", lw=1.3, ls="--", label="Real penalty")
    for name, label, colour, ls, lw in [("efuel_low", "Low e-fuel cost", LIGHT, "-", 1.7),
                                        ("base", "Central e-fuel cost", "#8fb0dc", "-", 3.8),
                                        ("efuel_high", "High e-fuel cost", ORANGE, (0, (2.5, 1.2)), 1.3)]:
        a.plot(REPORTED, fleet(name).price.loc[2025:2050], color=colour, lw=lw, ls=ls, label=label)
    a.set(ylim=(0, 700), xlabel="Year", ylabel="Pool price (euros per t CO$_2$eq)")
    a.legend(loc="upper right", bbox_to_anchor=(1.08, 1.09), labelspacing=0.3)
    w = 0.4
    b.bar(LATE - w / 2, fleet("base").gap_t.loc[2040:2050] / 1e6, w, color=BLUE, label="Nominal (FuelEU)")
    b.bar(LATE + w / 2, fleet("indexed").gap_t.loc[2040:2050] / 1e6, w, color="#7fc8a9", edgecolor=GREEN, lw=0.6,
          hatch="////", label="Indexed")
    b.set(xlabel="Year", ylabel="Abatement gap (Mt CO$_2$eq)", ylim=(0, 12), xticks=LATE[::2])
    b.legend(loc="upper left", title="Penalty", alignment="left")
    _letter(a, "a")
    _letter(b, "b")
    return fig


def figure4():
    """RQ1: e-fuel cost of the cost classes against the real penalty; gap by inflation and EU ETS price."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"wspace": 0.42})
    for inflation in (0.01, 0.02, 0.03):
        level = penalty(2045, inflation)
        a.axhline(level, color="black", lw=1.0, ls="--")
        a.text(7.75, level + 5, f"Penalty,\n{100 * inflation:.0f}% inflation", fontsize=SMALL, ha="right",
               va="bottom", linespacing=1.1)
    share = 100 * summary().gap_share_2040_50
    for price, colour, marker in [(40, ORANGE, "s"), (80, BLUE, "o"), (160, GREEN, "D")]:
        a.plot(range(1, 6), efuel_cost_by_class(2045, price), color=colour, marker=marker, ms=5, lw=1.6,
               label=f"€{price}")
        runs = ["inflation1", "base", "inflation3"] if price == 80 else [
            f"ets{price}_inflation1", f"ets{price}", f"ets{price}_inflation3"]
        gap = share[runs].to_numpy()
        b.plot([1, 2, 3], gap, color=colour, marker=marker, ms=5, lw=1.8)
        b.text(3.1, gap[2], f"€{price}", color=colour, va="center")
        for k in (1, 2):
            if gap[k] > 3:
                b.text(k + 0.93, gap[k] + 0.7, f"{gap[k]:.0f}", color=colour, fontsize=SMALL, ha="right")
    b.plot([1, 3], [share["indexed"]] * 2, color="black", lw=1.1, ls="--")
    b.text(3.1, share["indexed"] + 0.2, "Indexed", va="center", fontsize=SMALL)
    b.text(3.75, 31.8, "EU ETS price in 2050:", fontsize=SMALL, va="top", ha="right", color="#444444")
    a.set(xlim=(0.65, 7.8), ylim=(150, 580), xticks=range(1, 6), xlabel="Cost class (1 = lowest fuel cost)",
          ylabel="Euros per t CO$_2$eq in 2045")
    a.legend(loc="lower right", title="E-fuel cost at an EU ETS price of", alignment="right", ncols=3,
             columnspacing=0.9, handlelength=1.3, bbox_to_anchor=(1.03, -0.02))
    b.set(xlim=(0.9, 3.75), ylim=(0, 32), xticks=[1, 2, 3], xlabel="Inflation (% a year)",
          ylabel="Abatement gap (% of required)")
    _letter(a, "a", -0.2)
    _letter(b, "b", -0.18)
    return fig


def figure5():
    """RQ2: abatement gap under three escalation counts, and how many of the paying ships had paid before."""
    names, labels = ["no_escalation", "base", "cumulative"], ["None", "FuelEU", "Cumulative"]
    colours = [GREY, BLUE, ORANGE]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.3, "width_ratios": [1.2, 1]})
    for name, label, colour, marker in zip(names, labels, colours, "soD"):
        a.plot(LATE, fleet(name).gap_t.loc[2040:2050] / 1e6, color=colour, lw=1.7, marker=marker, ms=4, label=label)
    a.set(xlabel="Year", ylabel="Abatement gap (Mt CO$_2$eq)", ylim=(0, 14.5), xticks=LATE[::2])
    a.legend(loc="upper left", title="Escalation count", alignment="left")
    S = 100 * summary().loc[names]
    x = np.arange(3)
    for shift, column, label, hatch in [(-0.2, "payers_paid_year_before_2040_50", "In the year before", None),
                                        (0.2, "payers_paid_any_earlier_year_2040_50", "In any earlier year", "///")]:
        b.bar(x + shift, S[column], 0.36, color=BLUE if hatch is None else "#a9c4e6", edgecolor=BLUE, hatch=hatch,
              lw=0.8, label=label)
        for i, v in enumerate(S[column]):
            b.text(i + shift, v + 0.8, f"{v:.0f}", ha="center", fontsize=SMALL)
    b.set(ylabel="Share of paying ships (%)", ylim=(0, 72), xticks=x, xlabel="Escalation count")
    b.set_xticklabels(labels)
    b.legend(loc="upper right", title="Had already paid", alignment="left", handlelength=1.4,
             bbox_to_anchor=(1.04, 1.03))
    _letter(a, "a", -0.13)
    _letter(b, "b", -0.22)
    return fig


FIGURES = {1: figure1, 2: figure2, 3: figure3, 4: figure4, 5: figure5}


def main(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for number, draw in FIGURES.items():
            fig = draw()
            fig.savefig(folder / f"Figure_{number}.pdf")
            plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else RES / "figures")
