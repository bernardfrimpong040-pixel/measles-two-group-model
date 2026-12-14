"""
Step 5 -- Why did each outbreak stop?  (version 4)

Four explanations are fitted to each outbreak (R0 held at 15 throughout):

  H1  small network      constant transmission; the network size N2eff is estimated
  H2  response only      the WHOLE community can be reached; transmission changes
                         smoothly by a factor m around day tc over about w days
                         (m, tc and w estimated)
  H3  network + change   N2eff estimated AND transmission may change
  H4  uneven             the WHOLE community can be reached, constant transmission,
      susceptibility     but susceptibility varies between people (gamma
                         distributed, squared CV kappa, estimated), so the most
                         susceptible are infected first and the outbreak slows

H1 and H4 are two different ways for susceptible depletion to end an outbreak
early; H2 is a response (or any other fall in transmission) without depletion.

Comparison
  * AIC = 2 x (number of free parameters) - 2 x log-likelihood
  * two parametric-bootstrap likelihood-ratio tests (100 replicates each):
      A. H1 vs H3: does a change in transmission add to a small network?
      B. H2 vs H3: does a small network add to a change in transmission?
    Data are simulated from the fitted null model, both models are refitted,
    and p = (1 + #{LR_b >= LR_observed}) / (B + 1).  This avoids the chi-squared
    approximation, which fails when parameters sit at their bounds.
The model's share of cases in the community is reported for information only.

West Texas has no published community size; H2 and H4 there use an assumed
5,000 (main) and are repeated with 2,000 and 15,000.

Outputs
  results/time_varying_models.csv
  results/lrt_bootstrap.csv
  figures/fig_time_varying_fits.png

Run from the project folder:   python src/05_time_varying.py   (about 30-60 minutes)
"""

from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import figstyle
from parameters import OUTBREAKS
from fitting import biweekly, fit, run_model, summaries, at_bound, DAYS_PER_PERIOD

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
R0_REF = 15.0
N_LRT = 100
TEXAS_SIZES = [2_000, 15_000]          # extra community sizes for H2/H4 in West Texas

MODELS = {   # name: (description, estimate network size?, time-varying?, heterogeneous?)
    "H1": ("small network", True, False, False),
    "H2": ("response only", False, True, False),
    "H3": ("network + change", True, True, False),
    "H4": ("uneven susceptibility", False, False, True),
}


def setting_for(name, n_periods, community_size=None):
    e = OUTBREAKS[name]
    T = n_periods * DAYS_PER_PERIOD
    return dict(N_general=e["N1"]["value"],
                community_size=community_size or e["N2"]["value"],
                N2eff_bounds=(50, e["N2"]["high"]),
                c22=e["cov2"]["value"],
                tc_bounds=(14, T - 14))       # change at least 2 weeks from either end


def load_cases(name):
    data = pd.read_csv(ROOT / "data" / "processed" / "outbreaks_weekly.csv",
                       parse_dates=["week_start"])
    g = data[data.outbreak == name]
    return biweekly(g.cases.values), g.week_start.iloc[0]


def fit_model(model, cases, setting, n_starts=None, warm=None, seed=1):
    desc, estimate_network, time_varying, hetero = MODELS[model]
    fixed = {"R0": R0_REF}
    if not estimate_network:
        fixed["N2eff"] = setting["community_size"]          # whole community can be reached
    if n_starts is None:
        n_starts = 16 if (time_varying or hetero) else 8
    par, ll, info = fit(cases, setting, fixed=fixed, time_varying=time_varying, hetero=hetero,
                        n_starts=n_starts, warm_start=warm, seed=seed, return_info=True)
    n_free = 4 + (1 if estimate_network else 0) + (3 if time_varying else 0) + (1 if hetero else 0)
    return par, ll, n_free, info


def simulate_counts(par, setting, n, rng):
    e1, e2 = run_model(par, setting, n)
    mu, k = e1 + e2, par["k"]
    lam = rng.gamma(shape=k, scale=mu / k) if k < 1e6 else mu
    return rng.poisson(lam).astype(float)


def lrt(null, alt, fits, cases, setting, rng):
    """Parametric-bootstrap likelihood-ratio test of model 'null' against 'alt'."""
    lr_obs = 2 * (fits[alt][1] - fits[null][1])
    lrs = []
    for b in range(N_LRT):
        y = simulate_counts(fits[null][0], setting, len(cases), rng)
        _, ll0, _, _ = fit_model(null, y, setting, n_starts=3, warm=fits[null][0], seed=500 + b)
        _, ll1, _, _ = fit_model(alt, y, setting, n_starts=4, warm=fits[alt][0], seed=900 + b)
        # the alternative contains the null, so its maximum cannot be lower
        lrs.append(max(0.0, 2 * (ll1 - ll0)))
    lrs = np.array(lrs)
    return dict(test=f"{null} vs {alt}", LR_observed=lr_obs,
                p_bootstrap=(1 + np.sum(lrs >= lr_obs)) / (N_LRT + 1),
                LR_boot_95=np.percentile(lrs, 95), B=N_LRT)


def analyse(name):
    cases, start_date = load_cases(name)
    setting = setting_for(name, len(cases))
    rows, curves, fits = [], {}, {}
    for model in MODELS:
        par, ll, n_free, info = fit_model(model, cases, setting)
        fits[model] = (par, ll)
        rows.append(model_row(name, model, par, ll, n_free, info, setting, cases, start_date))
        curves[model] = run_model(par, setting, len(cases))
        print(f"[{name}] {model} done: log-lik {ll:.2f}; at bound {info['at_bound']}", flush=True)
    # H3 contains H1 and H2: if its optimiser fell short of either, restart it from them
    for nested in ("H1", "H2"):
        if fits["H3"][1] < fits[nested][1]:
            par, ll, n_free, info = fit_model("H3", cases, setting, warm={**fits[nested][0]})
            if ll > fits["H3"][1]:
                fits["H3"] = (par, ll)
                rows = [r for r in rows if r["model"] != "H3"]
                rows.append(model_row(name, "H3", par, ll, n_free, info, setting, cases, start_date))
                curves["H3"] = run_model(par, setting, len(cases))
    if name == "west_texas":                                 # community size unknown
        for size in TEXAS_SIZES:
            s = setting_for(name, len(cases), community_size=size)
            for model in ("H2", "H4"):
                par, ll, n_free, info = fit_model(model, cases, s)
                rows.append(model_row(name, f"{model} (community {size:,})", par, ll, n_free,
                                      info, s, cases, start_date))
    rng = np.random.default_rng(7 + len(name))
    tests = [dict(outbreak=name, **lrt("H1", "H3", fits, cases, setting, rng)),
             dict(outbreak=name, **lrt("H2", "H3", fits, cases, setting, rng))]
    print(f"[{name}] bootstrap LRTs done: " +
          ", ".join(f"{t['test']} p={t['p_bootstrap']:.3f}" for t in tests), flush=True)
    return dict(name=name, rows=rows, curves=curves, cases=cases, start_date=start_date,
                tests=tests)


def model_row(name, model, par, ll, n_free, info, setting, cases, start_date):
    base = model.split(" ")[0]
    s = summaries(par, setting, cases)
    tv = MODELS[base][2]
    return {"outbreak": name, "model": model, "description": MODELS[base][0],
            "loglik": ll, "n_free": n_free, "AIC": 2 * n_free - 2 * ll,
            "theta": par["theta"], "s1": par["s1"], "N2eff": par["N2eff"], "k": par["k"],
            "m": par["m"], "w": par["w"] if tv else np.nan,
            "change_date": (start_date + pd.Timedelta(days=float(par["tc"]))).date() if tv else None,
            "kappa": par["kappa"], "at_bound": ";".join(info["at_bound"]) or "none", **s}


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    names = list(OUTBREAKS)
    with Pool(processes=3) as pool:
        out = {r["name"]: r for r in pool.map(analyse, names)}

    table = pd.DataFrame([row for n in names for row in out[n]["rows"]])
    main_models = table.model.isin(list(MODELS))
    best = table[main_models].groupby("outbreak").AIC.transform("min")
    table.loc[main_models, "dAIC"] = table.loc[main_models, "AIC"] - best
    table.to_csv(RESULTS / "time_varying_models.csv", index=False)
    tests = pd.DataFrame([t for n in names for t in out[n]["tests"]])
    tests.to_csv(RESULTS / "lrt_bootstrap.csv", index=False)

    print("\nMODEL COMPARISON (R0 = 15).  dAIC = AIC minus the best AIC for that outbreak")
    cols = ["model", "loglik", "n_free", "AIC", "dAIC", "N2eff", "m", "change_date", "w",
            "kappa", "Rv", "x_star", "community_share", "at_bound"]
    for n in names:
        print(f"\n  {figstyle.OUTBREAK_LABELS[n]}")
        print(table[table.outbreak == n][cols].round(3).to_string(index=False))
    print("\nBOOTSTRAP LIKELIHOOD-RATIO TESTS")
    print(tests.round(4).to_string(index=False))

    # ---- figure: the four models against the data
    # Methods: fig_time_varying_fits.png
    # 1. Bars: reported cases per two-week period.
    # 2. Lines: maximum-likelihood fits of H1-H4 (R0 fixed at 15); legend gives each model's dAIC.
    figstyle.apply()
    styles = {"H1": ("-", "#0b3c74"), "H2": ("--", "#c45a00"), "H3": ("-.", "#2a8a4a"),
              "H4": (":", "#6a3d9a")}
    fig, axes = plt.subplots(3, 1, figsize=(figstyle.FULL_WIDTH, 6.6), constrained_layout=True)
    for ax, n, letter in zip(axes, names, "abc"):
        o = out[n]
        dates = o["start_date"] + pd.to_timedelta(
            np.arange(len(o["cases"])) * DAYS_PER_PERIOD + DAYS_PER_PERIOD / 2, unit="D")
        ax.bar(dates, o["cases"], width=12, color="#d9d9d9", label="reported cases")
        for model, (e1, e2) in o["curves"].items():
            r = table[(table.outbreak == n) & (table.model == model)].iloc[0]
            ls, col = styles[model]
            ax.plot(dates, e1 + e2, color=col, ls=ls, lw=1.6,
                    label=f"{model} {MODELS[model][0]} (ΔAIC {r.dAIC:.1f})")
        ax.set_title(figstyle.OUTBREAK_LABELS[n])
        ax.set_ylabel("cases per 2 weeks")
        ax.margins(x=0.01)
        ax.legend(loc="upper right", fontsize=7)
        figstyle.panel_letter(ax, letter, dx=-0.07)
    fig.savefig(FIGURES / "fig_time_varying_fits.png")
    plt.close(fig)
    print("\nSaved results/time_varying_models.csv, lrt_bootstrap.csv, figures/fig_time_varying_fits.png")


if __name__ == "__main__":      # required on Windows when using multiprocessing
    main()
