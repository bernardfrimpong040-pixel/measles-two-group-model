"""
Step 10 -- What could have been known early?  (version 4)

For each outbreak we pretend to stand h = 2, 4, 6 and 8 weeks after
detection (the end of the first week in which cumulative cases reach 3) and
use only the weekly counts available then:

  1. Fit exponential growth, log E[cases in week t] = a + r t, by maximum
     likelihood with negative-binomial noise; a 95% profile-likelihood interval
     for r (2 x drop in log-likelihood <= 3.84).
  2. Convert the growth rate into a reproduction number with the Euler-Lotka
     equation of the staged model (model.R_from_growth; generation interval
     12 days, and 15 days as a check).
  3. The share of community transmission a response must block is then
     1 - 1/R (its small-community form; Section 3.2 of the paper).

The early estimates are compared with the full-outbreak fits
(results/fit_estimates.csv).  A planning chart shows the same relation for
any doubling time.

Outputs
  results/realtime.csv
  figures/fig_realtime.png

Run from the project folder:   python src/10_realtime.py   (under a minute)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
import matplotlib.pyplot as plt

import figstyle
from model import R_from_growth

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
HORIZONS = [2, 4, 6, 8]               # weeks after detection
GI = {"12 days": dict(D_E=7.0), "15 days": dict(D_E=10.0)}
NAMES = ["west_texas", "upstate_sc", "short_creek"]


def nb_loglik(y, mu, k):
    mu = np.maximum(mu, 1e-9)
    return np.sum(gammaln(y + k) - gammaln(k) - gammaln(y + 1)
                  + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))


def fit_growth(y, r_fixed=None):
    """Maximum likelihood for log mu_t = a + r t (t in weeks), dispersion k."""
    t = np.arange(len(y), dtype=float)

    def nll(x):
        a, r, logk = (x[0], r_fixed, x[1]) if r_fixed is not None else x
        return -nb_loglik(y, np.exp(a + r * t), np.exp(logk))

    a0 = np.log(max(y[-1], 1.0)) - (0.3 if r_fixed is None else r_fixed) * t[-1]
    x0 = [a0, 1.0] if r_fixed is not None else [a0, 0.3, 1.0]
    best = None
    for start_k in (0.0, 1.0, 3.0):
        x0[-1] = start_k
        res = minimize(nll, x0, method="Nelder-Mead",
                       options=dict(maxiter=4000, xatol=1e-7, fatol=1e-8))
        if best is None or res.fun < best.fun:
            best = res
    return best


def growth_with_ci(y):
    res = fit_growth(y)
    r_hat, ll_hat = res.x[1], -res.fun
    grid = np.linspace(r_hat - 1.5, r_hat + 1.5, 601)
    prof = np.array([-fit_growth(y, r_fixed=r).fun for r in grid])
    inside = grid[2 * (ll_hat - prof) <= 3.84]
    return r_hat, inside.min(), inside.max()


def main():
    data = pd.read_csv(ROOT / "data" / "processed" / "outbreaks_weekly.csv",
                       parse_dates=["week_start"])
    full = pd.read_csv(RESULTS / "fit_estimates.csv").set_index("outbreak")
    rows = []
    for name in NAMES:
        g = data[data.outbreak == name].reset_index(drop=True)
        detect = int(g.index[g.cumulative >= 3][0])              # detection week (index)
        for h in HORIZONS:
            y = g.cases.values[: detect + h + 1].astype(float)
            r_w, lo_w, hi_w = growth_with_ci(y)                  # per week
            row = {"outbreak": name, "weeks_after_detection": h,
                   "data_up_to": (g.week_start[detect + h] + pd.Timedelta(days=6)).date(),
                   "cases_so_far": int(y.sum()), "r_per_day": r_w / 7,
                   "r_lo": lo_w / 7, "r_hi": hi_w / 7,
                   "doubling_days": np.log(2) / (r_w / 7) if r_w > 0 else np.inf}
            for label, kw in GI.items():
                R = [float(R_from_growth(r / 7, **kw)) for r in (r_w, lo_w, hi_w)]
                tag = label.split()[0]
                row[f"R_{tag}"], row[f"R_{tag}_lo"], row[f"R_{tag}_hi"] = R
                row[f"x_{tag}"] = max(0.0, 1 - 1 / R[0])
                row[f"x_{tag}_lo"] = max(0.0, 1 - 1 / R[1])
                row[f"x_{tag}_hi"] = max(0.0, 1 - 1 / R[2])
            row["x_full_fit"] = full.loc[name, "x_star"]
            row["x_full_lo"], row["x_full_hi"] = full.loc[name, "x_star_lo"], full.loc[name, "x_star_hi"]
            rows.append(row)
    rt = pd.DataFrame(rows)
    rt.to_csv(RESULTS / "realtime.csv", index=False)
    pd.set_option("display.width", 220)
    print(rt[["outbreak", "weeks_after_detection", "data_up_to", "cases_so_far", "doubling_days",
              "R_12", "R_12_lo", "R_12_hi", "x_12", "x_12_lo", "x_12_hi", "x_15", "x_full_fit",
              "x_full_lo", "x_full_hi"]].round(3).to_string(index=False))

    # ---- figure
    # Methods: fig_realtime.png
    # 1. Weekly counts up to h weeks after detection (cumulative cases >= 3); exponential growth
    #    fitted by negative-binomial maximum likelihood, 95% profile-likelihood interval.
    # 2. Growth converted to R by the Euler-Lotka equation (generation interval 12 days); x = 1 - 1/R.
    # 3. Grey line: the 50% that isolation at rash onset removes when every case is found at once.
    # 4. Right: x = 1 - 1/R against the doubling time of cases, for generation intervals of 12 and
    #    15 days (Euler-Lotka with 4 latent and 4 infectious stages).
    figstyle.apply()
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.FULL_WIDTH, 3.0), constrained_layout=True)
    ax = axes[0]
    offsets = {"west_texas": -0.25, "upstate_sc": 0.0, "short_creek": 0.25}
    for name in NAMES:
        g = rt[rt.outbreak == name]
        col = figstyle.OUTBREAK_COLORS[name]
        xpos = g.weeks_after_detection + offsets[name]
        ax.errorbar(xpos, 100 * g.x_12, yerr=[100 * (g.x_12 - g.x_12_lo), 100 * (g.x_12_hi - g.x_12)],
                    fmt=figstyle.OUTBREAK_MARKERS[name], color=col, ms=4, capsize=2, lw=1,
                    label=figstyle.OUTBREAK_LABELS[name])
    ax.axhline(50, color=figstyle.GREY, lw=0.8)
    ax.set_xticks(HORIZONS)
    ax.set_xlabel("weeks after detection (data available)")
    ax.set_ylabel("transmission to block, $1-1/\\mathcal{R}$ (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(1.2, 8.8)
    ax.set_title("Target estimated from the first weeks")
    ax.legend(loc="upper right", fontsize=7)
    figstyle.panel_letter(ax, "a", dx=-0.15)

    ax = axes[1]
    td = np.linspace(4, 60, 400)
    for (label, kw), ls in zip(GI.items(), ("-", "--")):
        x = 1 - 1 / R_from_growth(np.log(2) / td, **kw)
        ax.plot(td, 100 * x, color="black", ls=ls, lw=1.2, label=f"generation interval {label}")
    ax.axhline(50, color=figstyle.GREY, lw=0.8)
    ax.text(59, 51, "isolation at rash onset", color=figstyle.GREY, fontsize=7,
            va="bottom", ha="right")
    ax.set_xlabel("doubling time of reported cases (days)")
    ax.set_ylabel("transmission to block (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Planning chart: target from doubling time")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_xlim(4, 60)
    figstyle.panel_letter(ax, "b", dx=-0.15)
    fig.savefig(FIGURES / "fig_realtime.png")
    plt.close(fig)
    print("\nSaved results/realtime.csv and figures/fig_realtime.png")


if __name__ == "__main__":
    main()
