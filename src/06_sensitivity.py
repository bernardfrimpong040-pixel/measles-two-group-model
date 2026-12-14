"""
Step 6 -- Sensitivity and robustness (version 4).

A. Fixed inputs.  Refit the main model (H1, R0 = 15) with each fixed input
   moved, one at a time: the CDC-based 10-day latent period (generation
   interval 15 days), infectious periods of 6 and 9 days, two-dose efficacy
   0.93 and 0.99, two instead of four stages, and weekly instead of two-week data.
B. Under-reporting.  Refit with every count multiplied by 2, 3, 5 and 6.5
   (true cases = factor x reported; the network may then be that much larger).
C. Data choices.  Refit with
     West Texas: Gaines County cases only (report date, county file);
     South Carolina: Spartanburg County cases only;
     Short Creek: every Utah district plus Mohave County (the outbreak spread
       beyond the Southwest Utah district);
     each outbreak: at least 80% of cases required to be in the community
       (official reports say cases were mostly there); a general population
       10 times larger; the first two-week period dropped; the last two dropped.
D. Stochastic check.  500 runs of a stochastic (binomial tau-leap) version of
   each fitted model: how often does the outbreak die out early, and how does
   the spread of final sizes compare with the deterministic total?
E. Elasticities of R_v and x* at the fitted values (several are fixed by the
   formulas, e.g. R_v is proportional to R0, so they are reported for
   completeness only).

Outputs
  results/sensitivity_oat.csv, under_reporting.csv, data_checks.csv,
  stochastic_check.csv, elasticities.csv

Run from the project folder:   python src/06_sensitivity.py   (about 15-25 minutes)
"""

import importlib
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd

from parameters import OUTBREAKS
from model import reproduction_number, critical_reduction
from fitting import (biweekly, fit, summaries, model_parameters, initial_vector,
                     DAYS_PER_PERIOD)
from fastsim import tau_leap_total

prep = importlib.import_module("01_prepare_data")      # case-series helpers

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
R0_REF = 15.0
UNDER = (2, 3, 5, 6.5)
N_STOCH = 500

SCENARIOS = [   # (label, changes to the setting, use weekly data?)
    ("baseline",                      {},                              False),
    ("latent period 10 days (T_g 15)", {"D_E": 10.0},                   False),
    ("infectious period 6 days",      {"D_I": 6.0},                    False),
    ("infectious period 9 days",      {"D_I": 9.0},                    False),
    ("two-dose efficacy 0.93",        {"eps2": 0.93},                  False),
    ("two-dose efficacy 0.99",        {"eps2": 0.99},                  False),
    ("two stages each",               {"m_stages": 2, "n_stages": 2},  False),
    ("weekly data",                   {"period_days": 7},              True),
]


def base_setting(name):
    e = OUTBREAKS[name]
    return dict(N_general=e["N1"]["value"], community_size=e["N2"]["value"],
                N2eff_bounds=(50, e["N2"]["high"]), c22=e["cov2"]["value"])


def load_weekly(name):
    data = pd.read_csv(ROOT / "data" / "processed" / "outbreaks_weekly.csv")
    return data[data.outbreak == name].cases.values.astype(float)


def main_fit(name):
    return pd.read_csv(RESULTS / "fit_estimates.csv").set_index("outbreak").loc[name]


def warm_of(st):
    return {k: st[k] for k in ("theta", "s1", "N2eff", "I0", "k")}


def refit(cases, setting, warm, n_starts=6):
    par, ll = fit(cases, setting, fixed={"R0": R0_REF}, n_starts=n_starts, warm_start=warm)
    return par, ll, summaries(par, setting, cases)


def short(row):
    return {k: row[k] for k in ("Rv", "x_star", "one_minus_inv_Rv", "c2_star",
                                "susceptibles_in_network", "community_share")}


# ---------------------------------------------------------------- A and B
def oat_and_under(name):
    weekly = load_weekly(name)
    warm = warm_of(main_fit(name))
    rows, ur = [], []
    for label, changes, use_weekly in SCENARIOS:
        setting = {**base_setting(name), **changes}
        cases = weekly if use_weekly else biweekly(weekly)
        par, ll, s = refit(cases, setting, warm)
        rows.append({"outbreak": name, "scenario": label, "loglik": ll,
                     "theta": par["theta"], "N2eff": par["N2eff"], "s1": par["s1"], **s})
    for mult in (1, *UNDER):
        setting = base_setting(name)
        lo, hi = setting["N2eff_bounds"]
        setting["N2eff_bounds"] = (lo, hi * mult)
        cases = np.round(mult * biweekly(weekly))
        w = {**warm, "N2eff": min(warm["N2eff"] * mult, 0.9 * hi * mult)}
        par, ll, s = refit(cases, setting, w, n_starts=8)
        ur.append({"outbreak": name, "multiplier": mult, "N2eff": par["N2eff"], **short(s)})
    print(f"[{name}] A and B done", flush=True)
    return rows, ur


# ---------------------------------------------------------------- C. data choices
def alternative_series():
    """Weekly series for the data checks, from the same pinned county file."""
    county = pd.read_csv(ROOT / "data" / "raw" / "measles_county_all_updates.csv",
                         parse_dates=["date"])
    utah = sorted(c for c in county.location_name.unique() if str(c).endswith(", Utah"))
    return {
        "west_texas": ("Gaines County only (report date)",
                       prep.county_weekly(county, ["Gaines, Texas"], "2025-01-12", "2025-08-31")),
        "upstate_sc": ("Spartanburg County only",
                       prep.county_weekly(county, ["Spartanburg, South Carolina"],
                                          "2025-09-07", "2026-04-26")),
        "short_creek": ("all Utah districts + Mohave County",
                        prep.county_weekly(county, utah + ["Mohave, Arizona"],
                                           "2025-06-22", "2026-05-31")),
    }


def data_checks(args):
    name, alt_label, alt_weekly = args
    weekly = load_weekly(name)
    warm = warm_of(main_fit(name))
    rows = []
    variants = [
        (alt_label, biweekly(alt_weekly), base_setting(name)),
        ("at least 80% of cases in the community", biweekly(weekly),
         {**base_setting(name), "min_community_share": 0.8}),
        ("general population x10", biweekly(weekly),
         {**base_setting(name), "N_general": 10 * OUTBREAKS[name]["N1"]["value"]}),
        ("first period dropped", biweekly(weekly)[1:], base_setting(name)),
        ("last two periods dropped", biweekly(weekly)[:-2], base_setting(name)),
    ]
    for label, cases, setting in variants:
        par, ll, s = refit(cases, setting, warm, n_starts=8)
        rows.append({"outbreak": name, "check": label, "cases_total": cases.sum(),
                     "N2eff": par["N2eff"], **short(s)})
    print(f"[{name}] C done", flush=True)
    return rows


# ---------------------------------------------------------------- D. stochastic
def stochastic(name):
    st = main_fit(name)
    setting = base_setting(name)
    par = {"R0": R0_REF, **warm_of(st), "m": 1.0, "tc": 0.0, "w": 7.0, "kappa": 0.0}
    p = model_parameters(par, setting)
    y0 = initial_vector(par, setting, p)
    totals = np.array([tau_leap_total(y0, p["beta"], p["theta"], p["eps1"], p["eps2"], p["N1"],
                                      p["N2"], p["m"] / p["D_E"], p["n"] / p["D_I"], p["m"], p["n"],
                                      0.25, 1500.0, 1000 + i) for i in range(N_STOCH)])
    big = totals[totals >= 20]
    return {"outbreak": name, "deterministic_total": st.predicted_total,
            "share_dying_out_below_20": float(np.mean(totals < 20)),
            "median_total_if_established": float(np.median(big)) if len(big) else np.nan,
            "p05_total_if_established": float(np.percentile(big, 5)) if len(big) else np.nan,
            "p95_total_if_established": float(np.percentile(big, 95)) if len(big) else np.nan,
            "runs": N_STOCH}


# ---------------------------------------------------------------- E. elasticities
def elasticities(name):
    st = main_fit(name)
    setting = base_setting(name)
    N1 = setting["N_general"]
    x0 = dict(R0=R0_REF, theta=st.theta, s1=st.s1, s2=1 - 0.97 * setting["c22"],
              p2=st.N2eff / (N1 + st.N2eff))

    def outputs(R0, theta, s1, s2, p2):
        return (reproduction_number(R0, theta, 1 - p2, s1, s2),
                critical_reduction(R0, theta, 1 - p2, s1, s2))

    base = outputs(**x0)
    rows = []
    for param in x0:
        if x0[param] == 0:
            rows.append({"outbreak": name, "parameter": param, "index_Rv": 0.0, "index_x_star": 0.0})
            continue
        up = outputs(**{**x0, param: x0[param] * 1.01})
        down = outputs(**{**x0, param: x0[param] * 0.99})
        idx = [((u - d) / b) / 0.02 for u, d, b in zip(up, down, base)]
        rows.append({"outbreak": name, "parameter": param, "index_Rv": idx[0], "index_x_star": idx[1]})
    return rows


# ---------------------------------------------------------------- main
def main():
    names = list(OUTBREAKS)
    alts = alternative_series()
    with Pool(processes=3) as pool:
        ab = pool.map(oat_and_under, names)
        dc = pool.map(data_checks, [(n, alts[n][0], alts[n][1].values.astype(float)) for n in names])
        sto = pool.map(stochastic, names)

    oat = pd.DataFrame([r for rows, _ in ab for r in rows])
    ur = pd.DataFrame([r for _, rows in ab for r in rows])
    dchk = pd.DataFrame([r for rows in dc for r in rows])
    stoch = pd.DataFrame(sto)
    el = pd.DataFrame([r for n in names for r in elasticities(n)])
    oat.to_csv(RESULTS / "sensitivity_oat.csv", index=False)
    ur.to_csv(RESULTS / "under_reporting.csv", index=False)
    dchk.to_csv(RESULTS / "data_checks.csv", index=False)
    stoch.to_csv(RESULTS / "stochastic_check.csv", index=False)
    el.to_csv(RESULTS / "elasticities.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nA. ONE-AT-A-TIME REFITS (R0 = 15)")
    print(oat[["outbreak", "scenario", "Rv", "x_star", "N2eff", "susceptibles_in_network"]]
          .round(3).to_string(index=False))
    print("\nB. UNDER-REPORTING (true cases = multiplier x reported)")
    print(ur.round(3).to_string(index=False))
    print("\nC. DATA CHECKS")
    print(dchk.round(3).to_string(index=False))
    print("\nD. STOCHASTIC CHECK")
    print(stoch.round(3).to_string(index=False))
    print("\nE. ELASTICITIES")
    print(el.round(3).to_string(index=False))


if __name__ == "__main__":      # required on Windows when using multiprocessing
    main()
