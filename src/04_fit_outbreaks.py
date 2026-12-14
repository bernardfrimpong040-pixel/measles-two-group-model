"""
Step 4 -- Fit the two-group model to each outbreak (version 4).

What this script does, for each of the three outbreaks
  1. MAIN FIT with R0 held at 15 (the middle of the literature range), from
     8 random starts; the fit is repeated with two other random seeds to check
     that the optimiser finds the same maximum.
  2. R0 PROFILE: hold R0 at 8, 10, ..., 25 and refit everything else.
     If the best log-likelihood barely changes, the data cannot tell these
     R0 values apart.  We then check whether the quantities we care about
     (R_v, the share of transmission to block x*) stay the same along it.
  3. PARAMETRIC BOOTSTRAP (200 replicates): simulate negative-binomial case
     counts from the fitted model, refit each replicate, and take the 2.5% and
     97.5% percentiles of every reported quantity as its 95% interval.
  4. West Texas only: refit with other values of the (unknown) community
     coverage, to see which results depend on that assumption.

Outputs
  results/fit_estimates.csv         main estimates with 95% bootstrap intervals
  results/fit_checks.csv            convergence, seeds and parameters at bounds
  results/profile_R0.csv            R0 profile (identifiability evidence)
  results/bootstrap_fits.csv        every bootstrap refit
  results/texas_coverage_check.csv  West Texas coverage sensitivity
  figures/fig_model_fits.png        data vs fitted model (with bootstrap band)
  figures/fig_profiles.png          R0 profile and what stays stable

Run from the project folder:   python src/04_fit_outbreaks.py   (about 20-30 minutes)
"""

from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figstyle
from parameters import OUTBREAKS
from fitting import biweekly, fit, run_model, summaries, negbin_loglik, DAYS_PER_PERIOD

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

R0_REF = 15.0                               # reference value for the main fit
R0_GRID = [8, 10, 12, 15, 18, 21, 25]       # values used in the R0 profile
N_BOOT = 200                                # bootstrap replicates
TEXAS_COVERAGE_CHECK = [0.10, 0.30, 0.50]
REPORTED = ["R0_theta", "Rv", "x_star", "c2_star", "one_minus_inv_Rv", "N2eff",
            "susceptibles_in_network", "theta", "s1", "community_share", "predicted_total"]
LABELS = {"west_texas": "West Texas 2025", "upstate_sc": "Upstate South Carolina 2025–26",
          "short_creek": "Short Creek (UT–AZ) 2025–26"}
DATE_BASIS = {"west_texas": "rash-onset week", "upstate_sc": "report week",
              "short_creek": "report week"}


# ---------------------------------------------------------------- settings
def setting_for(name, **changes):
    """Fixed, sourced numbers for one outbreak (from parameters.py)."""
    e = OUTBREAKS[name]
    s = dict(
        N_general=e["N1"]["value"],                   # general population of the area
        community_size=e["N2"]["value"],              # whole community (H2/H4 only)
        N2eff_bounds=(50, e["N2"]["high"]),           # network: 50 people up to the community
        c22=e["cov2"]["value"],                       # community two-dose coverage
    )
    s.update(changes)
    return s


def load_cases(name):
    data = pd.read_csv(ROOT / "data" / "processed" / "outbreaks_weekly.csv",
                       parse_dates=["week_start"])
    g = data[data.outbreak == name]
    return biweekly(g.cases.values), g.week_start.iloc[0]


def row_of(par, setting, cases, **extra):
    s = summaries(par, setting, cases)
    return {**extra, **{k: par[k] for k in ("theta", "s1", "N2eff", "I0", "k")}, **s}


# ---------------------------------------------------------------- one outbreak
def analyse(name):
    """All fits for one outbreak. Runs in its own process."""
    cases, start_date = load_cases(name)
    setting = setting_for(name)
    print(f"[{name}] started ({len(cases)} two-week periods, {int(cases.sum())} cases)",
          flush=True)

    # 1. main fit and seed check -------------------------------------------
    best, best_ll, info = fit(cases, setting, fixed={"R0": R0_REF}, n_starts=8,
                              return_info=True)
    seed_lls = [fit(cases, setting, fixed={"R0": R0_REF}, n_starts=8, seed=sd)[1]
                for sd in (2, 3)]
    check = {"outbreak": name, "loglik": best_ll, "converged": info["converged"],
             "at_bound": ";".join(info["at_bound"]) or "none",
             "loglik_seed2": seed_lls[0], "loglik_seed3": seed_lls[1],
             "max_seed_difference": max(abs(best_ll - x) for x in seed_lls),
             "starts_within_0.01": int(np.sum(np.array(info["loglik_by_start"]) > best_ll - 0.01))}
    print(f"[{name}] main fit done: log-lik = {best_ll:.3f}; at bound: {check['at_bound']}",
          flush=True)

    # 2. R0 profile ---------------------------------------------------------
    r0_rows, warm = [], best
    for R0 in R0_GRID:
        par, ll = fit(cases, setting, fixed={"R0": R0}, n_starts=3, warm_start=warm)
        warm = par
        r0_rows.append(row_of(par, setting, cases, outbreak=name, R0=R0, loglik=ll))
    print(f"[{name}] R0 profile done", flush=True)

    # 3. parametric bootstrap ------------------------------------------------
    e1, e2 = run_model(best, setting, len(cases))
    mu, k = e1 + e2, best["k"]
    rng = np.random.default_rng(2026 + len(name))
    boot_rows = []
    for b in range(N_BOOT):
        # negative binomial with mean mu and dispersion k (gamma-Poisson mixture)
        lam = rng.gamma(shape=k, scale=mu / k) if k < 1e6 else mu
        y = rng.poisson(lam).astype(float)
        par, ll = fit(y, setting, fixed={"R0": R0_REF}, n_starts=3, warm_start=best, seed=100 + b)
        boot_rows.append(row_of(par, setting, y, outbreak=name, replicate=b, loglik=ll))
        if (b + 1) % 50 == 0:
            print(f"[{name}] bootstrap {b + 1}/{N_BOOT}", flush=True)

    # 4. West Texas coverage check -----------------------------------------
    cov_rows = []
    if name == "west_texas":
        for c22 in TEXAS_COVERAGE_CHECK:
            s = setting_for(name, c22=c22)
            par, ll = fit(cases, s, fixed={"R0": R0_REF}, n_starts=6, warm_start=best)
            cov_rows.append(row_of(par, s, cases, c22_assumed=c22, loglik=ll))
        print(f"[{name}] coverage check done", flush=True)

    # 5. community-confined fit: official reports say cases were mostly in the
    #    community, so refit with at least 80% of predicted cases there ----------
    s80 = {**setting, "min_community_share": 0.8}
    par80, _ = fit(cases, s80, fixed={"R0": R0_REF}, n_starts=12, warm_start=best)
    f1, f2 = run_model(par80, setting, len(cases))
    ll80 = negbin_loglik(cases, f1 + f2, par80["k"])          # without the penalty
    row80 = row_of(par80, setting, cases, outbreak=name, loglik=ll80,
                   loglik_drop=best_ll - ll80, R0_fixed=R0_REF,
                   observed_total=cases.sum())
    print(f"[{name}] community-confined fit done: log-lik {ll80:.2f} "
          f"(drop {best_ll - ll80:.2f})", flush=True)

    # bootstrap band for the fitted curve (2.5-97.5% of the refitted means)
    curves = np.array([sum(run_model({**best, **{k: r[k] for k in ("theta", "s1", "N2eff", "I0", "k")}},
                                     setting, len(cases))) for r in boot_rows])
    return dict(name=name, cases=cases, start_date=start_date, best=best, best_ll=best_ll,
                fitted=(e1, e2), band=np.percentile(curves, [2.5, 97.5], axis=0),
                r0_rows=r0_rows, boot_rows=boot_rows, cov_rows=cov_rows, row80=row80,
                check=check, setting=setting)


# ---------------------------------------------------------------- main
def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    names = list(OUTBREAKS)

    with Pool(processes=min(3, len(names))) as pool:
        out = {r["name"]: r for r in pool.map(analyse, names)}

    r0_prof = pd.DataFrame([row for n in names for row in out[n]["r0_rows"]])
    r0_prof.to_csv(RESULTS / "profile_R0.csv", index=False)
    boot = pd.DataFrame([row for n in names for row in out[n]["boot_rows"]])
    boot.to_csv(RESULTS / "bootstrap_fits.csv", index=False)
    pd.DataFrame(out["west_texas"]["cov_rows"]).to_csv(
        RESULTS / "texas_coverage_check.csv", index=False)
    pd.DataFrame([out[n]["check"] for n in names]).to_csv(RESULTS / "fit_checks.csv", index=False)
    pd.DataFrame([out[n]["row80"] for n in names]).to_csv(RESULTS / "fit_community80.csv", index=False)

    rows = []
    for n in names:
        o = out[n]
        b = o["best"]
        row = row_of(b, o["setting"], o["cases"], outbreak=n, loglik=o["best_ll"], R0_fixed=R0_REF,
                     observed_total=o["cases"].sum())
        g = boot[boot.outbreak == n]
        for q in REPORTED:
            # x* is undefined (nan) in replicates where the general population could
            # sustain an outbreak by itself (K11 >= 1); those count as x* = 1 (above
            # every finite value), so the interval stays an honest bound.
            vals = g[q].fillna(1.0) if q == "x_star" else g[q]
            row[f"{q}_lo"], row[f"{q}_hi"] = np.percentile(vals, [2.5, 97.5])
        row["share_K11_at_least_1"] = float(g.x_star.isna().mean())
        row["P_x_star_below_0.5"] = float(np.mean(g.x_star.fillna(1.0) < 0.5))
        rows.append(row)
    est = pd.DataFrame(rows)
    est.to_csv(RESULTS / "fit_estimates.csv", index=False)

    # ---- printed summary
    print("\nMAIN ESTIMATES (R0 held at 15; 95% parametric-bootstrap intervals)")
    for _, r in est.iterrows():
        print(f"  {LABELS[r.outbreak]}")
        for q, fmt in (("Rv", ".2f"), ("x_star", ".3f"), ("one_minus_inv_Rv", ".3f"),
                       ("N2eff", ".0f"), ("susceptibles_in_network", ".0f"),
                       ("theta", ".3f"), ("community_share", ".2f")):
            print(f"     {q:24s} {r[q]:{fmt}}  [{r[q + '_lo']:{fmt}}, {r[q + '_hi']:{fmt}}]")
        print(f"     s1 = {r.s1:.4f}  k = {r.k:.2f}  predicted {r.predicted_total:.0f} "
              f"(observed {r.observed_total:.0f})  P(x* < 0.5) = {r['P_x_star_below_0.5']:.2f}")
    print("\nFIT CHECKS")
    print(pd.DataFrame([out[n]["check"] for n in names]).to_string(index=False))

    print("\nR0 PROFILE (identifiability): spread across R0 = 8 ... 25")
    for n in names:
        g = r0_prof[r0_prof.outbreak == n]
        print(f"  {n:12s} log-lik range {g.loglik.max() - g.loglik.min():.2f}   "
              f"R_v {g.Rv.min():.2f}-{g.Rv.max():.2f}   "
              f"x* {100 * g.x_star.min():.1f}-{100 * g.x_star.max():.1f}%   "
              f"theta {g.theta.min():.3f}-{g.theta.max():.3f}   "
              f"R0*s1 {(g.R0 * g.s1).min():.3f}-{(g.R0 * g.s1).max():.3f}")

    print("\nWEST TEXAS: dependence on the assumed community coverage")
    for r in out["west_texas"]["cov_rows"]:
        print(f"  coverage {r['c22_assumed']:.2f}: log-lik {r['loglik']:.2f}  "
              f"R_v {r['Rv']:.2f}  x* {100 * r['x_star']:.1f}%  c2* {100 * r['c2_star']:.1f}%  "
              f"network {r['N2eff']:.0f}")

    figstyle.apply()
    # ---- Figure: data vs fits (data shown here, so no separate data figure)
    # Methods: fig_model_fits.png
    # 1. Bars: reported cases per two-week period (JHU repository, pinned commit).
    # 2. Lines: the main fit (R0 fixed at 15), total and community network.
    # 3. Band: 2.5-97.5 percentiles of the fitted mean over 200 parametric-bootstrap refits.
    fig, axes = plt.subplots(3, 1, figsize=(figstyle.FULL_WIDTH, 6.6), constrained_layout=True)
    for ax, n, letter in zip(axes, names, "abc"):
        o = out[n]
        col = figstyle.OUTBREAK_COLORS[n]
        dates = o["start_date"] + pd.to_timedelta(
            np.arange(len(o["cases"])) * DAYS_PER_PERIOD + DAYS_PER_PERIOD / 2, unit="D")
        e1, e2 = o["fitted"]
        ax.bar(dates, o["cases"], width=12, color="#d9d9d9", label="reported cases")
        ax.fill_between(dates, o["band"][0], o["band"][1], color=col, alpha=0.18, lw=0,
                        label="95% bootstrap band")
        ax.plot(dates, e1 + e2, color=col, lw=1.8, label="model, all cases")
        ax.plot(dates, e2, color=col, lw=1.1, ls="--", label="model, community network")
        ax.set_title(f"{LABELS[n]} ({DATE_BASIS[n]})")
        ax.set_ylabel("cases per 2 weeks")
        ax.margins(x=0.01)
        ax.legend(loc="upper right")
        figstyle.panel_letter(ax, letter, dx=-0.07)
    fig.savefig(FIGURES / "fig_model_fits.png")
    plt.close(fig)

    # ---- Figure: R0 profile
    # Methods: fig_profiles.png
    # 1. R0 held fixed at each grid value; every other parameter refitted (3 starts, warm start).
    # 2. Left: twice the drop in maximum log-likelihood from the best R0, with the 95% cut-off 3.84.
    # 3. Middle and right: best-fitting theta and the share of transmission to block x* along it.
    fig, axes = plt.subplots(1, 3, figsize=(figstyle.FULL_WIDTH, 2.5), constrained_layout=True)
    top = 0
    for n in names:
        g = r0_prof[r0_prof.outbreak == n]
        drop = 2 * (g.loglik.max() - g.loglik)
        top = max(top, drop.max())
        kw = dict(color=figstyle.OUTBREAK_COLORS[n], marker=figstyle.OUTBREAK_MARKERS[n], ms=3.5)
        axes[0].plot(g.R0, drop, label=LABELS[n], **kw)
        axes[1].plot(g.R0, g.theta, **kw)
        axes[2].plot(g.R0, 100 * g.x_star, **kw)
    axes[0].axhline(3.84, color=figstyle.GREY, ls=":", lw=1)
    axes[0].text(25, 3.84, "95% cut-off", color=figstyle.GREY, fontsize=7, ha="right", va="bottom")
    axes[0].set_ylim(-0.1, max(4.5, 1.15 * top))
    axes[0].set_ylabel(r"2 × drop in log-likelihood")
    axes[1].set_ylabel(r"best-fitting $\theta$")
    axes[2].set_ylabel(r"transmission to block, $x^*$ (%)")
    axes[2].set_ylim(0, 100)
    axes[0].set_title("Likelihood profile over $\\mathcal{R}_0$")
    axes[1].set_title("Best-fitting mixing $\\theta$")
    axes[2].set_title("Share of transmission to block")
    for ax, letter in zip(axes, "abc"):
        ax.set_xlabel(r"$\mathcal{R}_0$ (held fixed)")
        figstyle.panel_letter(ax, letter, dx=-0.25)
    axes[0].legend(loc="upper left", fontsize=7)
    fig.savefig(FIGURES / "fig_profiles.png")
    plt.close(fig)

    print("\nSaved results/fit_estimates.csv, fit_checks.csv, profile_R0.csv, bootstrap_fits.csv, "
          "texas_coverage_check.csv; figures/fig_model_fits.png, fig_profiles.png")


if __name__ == "__main__":      # required on Windows when using multiprocessing
    main()
