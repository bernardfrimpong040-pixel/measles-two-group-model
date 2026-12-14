"""
Step 12 -- Checks asked for by the reviewers of version 4.

A. Can the data tell the explanations apart?  For each outbreak the four
   explanations H1-H4 are fitted, and 25 data sets are simulated from each
   fitted explanation (negative-binomial noise with its fitted dispersion).
   All four explanations are refitted to every data set.  Reported:
     - how often AICc picks the explanation that generated the data;
     - the power of the bootstrap likelihood-ratio test of H1 against H3 (the
       share of data sets from H2 or H3 whose LR exceeds the 95% point of the
       test's null distribution, results/lrt_bootstrap.csv).
B. Does the early-growth estimate recover the target?  200 weekly data sets
   are simulated from each fitted explanation, with complete reporting and
   with reporting that rises from 30% to 100% over the first six weeks.  The
   early-growth procedure of 10_realtime.py (4 weeks after detection; 8 at
   Short Creek) is applied to each, and its estimate of 1 - 1/R is compared
   with the explanation's true 1 - 1/R_v and x*.
C. South Carolina's report-date artefacts.  The holiday backlog (week of
   28 Dec 2025) is spread over that week and the two before it, and the
   batch of 57 cases after four weeks of zeros (March 2026) is spread over
   those five weeks.  H1-H4 are refitted to the smoothed series.
D. Isolation at rash onset modelled exactly: isolation removes only the two
   infectious stages after the rash (instead of the same share of all four
   stages).  Constant responses from detection, main fits.

Outputs: results/model_confusion.csv, lrt_power.csv, realtime_validation.csv,
         sc_smoothed_models.csv, isolation_post_rash.csv
Run from the project folder:   python src/12_new_checks.py   (about 1-2 hours)
"""

import importlib
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from parameters import OUTBREAKS
from fitting import biweekly, run_model, summaries
from model import R_from_growth

tv = importlib.import_module("05_time_varying")
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NAMES = ["west_texas", "upstate_sc", "short_creek"]
MODELS = ["H1", "H2", "H3", "H4"]
N_SIM_A = 25
N_SIM_B = 200
HORIZON = {"west_texas": 4, "upstate_sc": 4, "short_creek": 8}


def aicc(ll, q, n):
    return 2 * q - 2 * ll + 2 * q * (q + 1) / (n - q - 1)


def fit_all(name, cases, setting, warm=None, n_starts=None):
    out = {}
    for m in MODELS:
        w = None if warm is None else warm[m]
        out[m] = tv.fit_model(m, cases, setting, n_starts=n_starts, warm=w)
    for nested in ("H1", "H2"):                      # H3 contains H1 and H2
        if out["H3"][1] < out[nested][1]:
            alt = tv.fit_model("H3", cases, setting, n_starts=n_starts, warm={**out[nested][0]})
            if alt[1] > out["H3"][1]:
                out["H3"] = alt
    return out


# ---------------------------------------------------------------- A
def part_a(name):
    cases, _ = tv.load_cases(name)
    setting = tv.setting_for(name, len(cases))
    base = fit_all(name, cases, setting)
    warm = {m: base[m][0] for m in MODELS}
    thr = pd.read_csv(RESULTS / "lrt_bootstrap.csv").set_index(["outbreak", "test"])
    thr13 = thr.loc[(name, "H1 vs H3"), "LR_boot_95"]
    rng = np.random.default_rng(12 + len(name))
    rows = []
    for truth in MODELS:
        for b in range(N_SIM_A):
            y = tv.simulate_counts(base[truth][0], setting, len(cases), rng)
            fits = fit_all(name, y, setting, warm=warm, n_starts=3)
            crit = {m: aicc(fits[m][1], fits[m][2], len(y)) for m in MODELS}
            rows.append(dict(outbreak=name, truth=truth, replicate=b,
                             chosen=min(crit, key=crit.get),
                             LR_H1_H3=max(0.0, 2 * (fits["H3"][1] - fits["H1"][1])),
                             threshold_H1_H3=thr13,
                             **{f"AICc_{m}": crit[m] for m in MODELS}))
        print(f"[{name}] A: truth {truth} done", flush=True)
    base_rows = []
    for m in MODELS:
        par, ll, q, _ = base[m]
        s = summaries(par, setting, cases)
        base_rows.append(dict(outbreak=name, model=m, loglik=ll, q=q, AIC=2 * q - 2 * ll,
                              AICc=aicc(ll, q, len(cases)), Rv=s["Rv"], x_star=s["x_star"],
                              one_minus_inv_Rv=s["one_minus_inv_Rv"],
                              **{k: par.get(k, np.nan) for k in ("theta", "s1", "N2eff", "I0", "k",
                                                                  "m", "tc", "w", "kappa")}))
    pd.DataFrame(rows).to_csv(RESULTS / f"model_confusion_{name}.csv", index=False)   # kept if a later step fails
    return rows, base_rows, base


# ---------------------------------------------------------------- B
def nb_ll(y, mu, k):
    mu = np.maximum(mu, 1e-9)
    return np.sum(gammaln(y + k) - gammaln(k) - gammaln(y + 1)
                  + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))


def fit_growth(y, r_fixed=None):
    t = np.arange(len(y), dtype=float)

    def nll(x):
        a, r, lk = (x[0], r_fixed, x[1]) if r_fixed is not None else x
        return -nb_ll(y, np.exp(a + r * t), np.exp(lk))
    best = None
    for k0 in (0.0, 2.0):
        r0 = 0.3 if r_fixed is None else r_fixed
        x0 = [np.log(max(y[-1], 1.0)) - r0 * t[-1]] + ([] if r_fixed is not None else [r0]) + [k0]
        res = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-6, fatol=1e-7))
        if best is None or res.fun < best.fun:
            best = res
    return best


def growth_ci(y):
    res = fit_growth(y)
    r_hat, ll_hat = res.x[1], -res.fun
    grid = np.linspace(r_hat - 1.0, r_hat + 1.0, 101)
    prof = np.array([-fit_growth(y, r).fun for r in grid])
    inside = grid[2 * (ll_hat - prof) <= 3.84]
    if inside.size == 0:                    # the optimiser missed the maximum; keep the point
        inside = np.array([r_hat])
    return r_hat, inside.min(), inside.max()


def weekly_mean(par, setting, n_weeks):
    s = {**setting, "period_days": 7}
    e1, e2 = run_model(par, s, n_weeks)
    return e1 + e2


def part_b(args):
    name, base = args
    cases, _ = tv.load_cases(name)
    setting = tv.setting_for(name, len(cases))
    n_weeks = 2 * len(cases)
    h = HORIZON[name]
    rng = np.random.default_rng(99 + len(name))
    rows = []
    for m in MODELS:
        par = base[m][0]
        s = summaries(par, setting, cases)
        mu = weekly_mean(par, setting, n_weeks)
        k_week = par["k"]
        for scenario in ("complete reporting", "reporting rises 30% to 100%"):
            rho = np.ones(n_weeks)
            if scenario != "complete reporting":
                rho = 0.3 + 0.7 * np.minimum(1.0, np.arange(n_weeks) / 6.0)
            for b in range(N_SIM_B):
                lam = rng.gamma(shape=k_week, scale=rho * mu / k_week) if k_week < 1e6 else rho * mu
                y = rng.poisson(lam).astype(float)
                cum = np.cumsum(y)
                if not (cum >= 3).any() or np.argmax(cum >= 3) + h + 1 > n_weeks:
                    continue
                d = int(np.argmax(cum >= 3))
                yy = y[: d + h + 1]
                if yy.sum() < 5:
                    rows.append(dict(outbreak=name, model=m, scenario=scenario, replicate=b,
                                     estimable=False))
                    continue
                try:
                    r, lo, hi = growth_ci(yy)
                except (ValueError, FloatingPointError):
                    rows.append(dict(outbreak=name, model=m, scenario=scenario, replicate=b,
                                     estimable=False))
                    continue
                est = [max(0.0, 1 - 1 / R_from_growth(v / 7)) for v in (r, lo, hi)]
                rows.append(dict(outbreak=name, model=m, scenario=scenario, replicate=b,
                                 estimable=True, x_early=est[0], x_lo=est[1], x_hi=est[2],
                                 true_one_minus_inv_Rv=s["one_minus_inv_Rv"], true_x_star=s["x_star"]))
        print(f"[{name}] B: {m} done", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / f"realtime_validation_{name}.csv", index=False)
    return rows


# ---------------------------------------------------------------- C
def part_c():
    data = pd.read_csv(ROOT / "data" / "processed" / "outbreaks_weekly.csv", parse_dates=["week_start"])
    g = data[data.outbreak == "upstate_sc"].reset_index(drop=True)
    y = g.cases.values.astype(float).copy()
    i = int(g.index[g.week_start == pd.Timestamp("2025-12-28")][0])
    y[i - 2: i + 1] = y[i - 2: i + 1].sum() / 3.0                      # holiday backlog
    spike = int(g.index[(g.week_start >= "2026-03-01") & (g.cases >= 40)][0])
    j0 = spike
    while j0 > 0 and y[j0 - 1] == 0:
        j0 -= 1
    y[j0: spike + 1] = y[j0: spike + 1].sum() / (spike + 1 - j0)        # batch after zeros
    cases = biweekly(y)
    setting = tv.setting_for("upstate_sc", len(cases))
    fits = fit_all("upstate_sc", cases, setting)
    rows = []
    for m in MODELS:
        par, ll, q, _ = fits[m]
        s = summaries(par, setting, cases)
        rows.append(dict(model=m, loglik=ll, q=q, AIC=2 * q - 2 * ll, AICc=aicc(ll, q, len(cases)),
                         Rv=s["Rv"], x_star=s["x_star"], community_share=s["community_share"],
                         k=par["k"], m=par.get("m", np.nan), tc=par.get("tc", np.nan),
                         w=par.get("w", np.nan), kappa=par.get("kappa", np.nan),
                         backlog_week=str(g.week_start[i].date()),
                         batch_weeks=f"{g.week_start[j0].date()} to {g.week_start[spike].date()}"))
    print("[upstate_sc] C done", flush=True)
    return rows


# ---------------------------------------------------------------- D
def part_d():
    c07 = importlib.import_module("07_control")
    import control as C
    rows = []
    for name in NAMES:
        s = c07.setup(name)
        p = s["p"]
        t = np.arange(0, s["T"] + 1e-9, c07.DT)
        z = np.zeros(len(t))
        none = c07.total_cases(C.rk4_forward(s["x0"], t, z, z, p), p)
        on = (t >= s["t_detect"]).astype(float)
        post = {**p, "iso_from": p["n"] // 2}
        for label, found in (("all cases found", 1.0), ("1/3 of cases found", 1 / 3),
                             ("1/6.5 of cases found", 1 / 6.5)):
            uni = c07.total_cases(C.rk4_forward(s["x0"], t, z, 0.5 * found * on, p), p)
            pr = c07.total_cases(C.rk4_forward(s["x0"], t, z, found * on, post), p)
            rows.append(dict(outbreak=name, isolation=label,
                             averted_uniform_pct=100 * (none - uni) / none,
                             averted_post_rash_pct=100 * (none - pr) / none))
    return rows


def refit_base(name):
    """Fits to the data and their AICc (step A's first stage, used when A is resumed)."""
    cases, _ = tv.load_cases(name)
    setting = tv.setting_for(name, len(cases))
    base = fit_all(name, cases, setting)
    base_rows = []
    for m in MODELS:
        par, ll, q, _ = base[m]
        s = summaries(par, setting, cases)
        base_rows.append(dict(outbreak=name, model=m, loglik=ll, q=q, AIC=2 * q - 2 * ll,
                              AICc=aicc(ll, q, len(cases)), Rv=s["Rv"], x_star=s["x_star"],
                              one_minus_inv_Rv=s["one_minus_inv_Rv"],
                              **{k: par.get(k, np.nan) for k in ("theta", "s1", "N2eff", "I0", "k",
                                                                  "m", "tc", "w", "kappa")}))
    return [], base_rows, base


def main():
    done = all((RESULTS / f"model_confusion_{n}.csv").exists() for n in NAMES)
    with Pool(3) as pool:
        a = pool.map(refit_base if done else part_a, NAMES)
        if done:                                   # resume: simulation results of A already saved
            a = [(pd.read_csv(RESULTS / f"model_confusion_{n}.csv").to_dict("records"), x[1], x[2])
                 for n, x in zip(NAMES, a)]
        pd.DataFrame([r for x in a for r in x[1]]).to_csv(RESULTS / "models_aicc.csv", index=False)
        base = {n: a[i][2] for i, n in enumerate(NAMES)}
        b = pool.map(part_b, [(n, base[n]) for n in NAMES])
    conf = pd.DataFrame([r for x in a for r in x[0]])
    conf.to_csv(RESULTS / "model_confusion.csv", index=False)
    pd.DataFrame([r for x in a for r in x[1]]).to_csv(RESULTS / "models_aicc.csv", index=False)
    val = pd.DataFrame([r for x in b for r in x])
    val.to_csv(RESULTS / "realtime_validation.csv", index=False)
    sc = pd.DataFrame(part_c())
    sc.to_csv(RESULTS / "sc_smoothed_models.csv", index=False)
    iso = pd.DataFrame(part_d())
    iso.to_csv(RESULTS / "isolation_post_rash.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nA1. HOW OFTEN AICc PICKS EACH EXPLANATION (rows: truth)")
    for n in NAMES:
        g = conf[conf.outbreak == n]
        print(f"  {n}\n" + pd.crosstab(g.truth, g.chosen, normalize="index").round(2).to_string())
    print("\nA2. POWER OF THE H1-vs-H3 TEST (share of data sets with LR above the null 95% point)")
    conf["reject"] = conf.LR_H1_H3 > conf.threshold_H1_H3
    print(conf.groupby(["outbreak", "truth"]).reject.mean().unstack().round(2).to_string())
    print("\nA3. AICc OF THE FITS TO THE DATA")
    print(pd.read_csv(RESULTS / "models_aicc.csv")[["outbreak", "model", "loglik", "q", "AIC", "AICc",
                                                    "Rv", "x_star"]].round(3).to_string(index=False))
    print("\nB. EARLY-GROWTH ESTIMATE vs TRUE TARGET")
    v = val[val.estimable == True].copy()
    v["cover_1_1R"] = (v.x_lo <= v.true_one_minus_inv_Rv) & (v.true_one_minus_inv_Rv <= v.x_hi)
    v["cover_x"] = (v.x_lo <= v.true_x_star) & (v.true_x_star <= v.x_hi)
    v["err_1_1R"] = v.x_early - v.true_one_minus_inv_Rv
    summ = v.groupby(["outbreak", "model", "scenario"]).agg(
        n=("x_early", "size"), median_estimate=("x_early", "median"),
        true_1_1R=("true_one_minus_inv_Rv", "first"), true_x=("true_x_star", "first"),
        median_error=("err_1_1R", "median"), coverage_1_1R=("cover_1_1R", "mean"),
        coverage_x=("cover_x", "mean"))
    est = val.groupby(["outbreak", "model", "scenario"]).estimable.mean().rename("share_estimable")
    summ = summ.join(est).reset_index()
    summ.to_csv(RESULTS / "realtime_validation_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))
    print("\nC. SOUTH CAROLINA, SMOOTHED SERIES")
    print(sc.round(3).to_string(index=False))
    print("\nD. ISOLATION OF THE POST-RASH STAGES ONLY vs THE SAME SHARE OF ALL STAGES")
    print(iso.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
