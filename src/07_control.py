"""
Step 7 -- Control analysis (version 4): what response would have worked, and when?

Uses the main fits (results/fit_estimates.csv; H1, R0 = 15) and the staged
model with two controls in the community network (see control.py):
  u1 = catch-up vaccination rate (per day; also post-exposure prophylaxis for
       contacts infected within about the last 2 days),
  u2 = share of community infectiousness removed by isolation and quarantine.

Limits
  u1 <= 0.01 per day : an intensive campaign (about 26% of the unvaccinated
                        per month).  ASSUMPTION, varied in part E.
  u2 <= 0.5          : isolating every case at rash onset (2 of 4 infectious
                        stages follow the rash).  If only a share rho of cases
                        is found, at most 0.5 * rho (part D).
Values of u2 above 0.5 need quarantine of exposed contacts; part B reports the
level each outbreak REQUIRED rather than assuming one.

The response starts at DETECTION: the end of the first week in which
cumulative cases reach 3 (CDC: an outbreak is 3 or more related cases).
Horizon: 1095 days from the start of the series (every outbreak has ended).

Parts
  A. Optimal strategies from detection (vaccination only, isolation only, both)
  B. Required level: share of transmission to block at the start (x*) and at
     detection, and cases averted by constant blocking u2 = 0, 0.1, ..., 1
  C. Timing: a strong response started earlier or later than detection
  D. Realistic scenarios: observed vaccine uptake (x1, x3, x10), isolation
     when only 1/3 or 1/6.5 of cases is found, PEP efficacy 0.83 vs 1
  E. Sensitivity of the optimal 'both' strategy to the cost weights
  F. Dose frontier: cases averted against doses, as doses get dearer

Outputs
  results/control_strategies.csv, control_required.csv, control_timing.csv,
  control_scenarios.csv, control_weights.csv, control_frontier.csv,
  control_profiles.csv, control_convergence.csv
  figures/fig_optimal_controls.png, fig_control_timing.png

Run from the project folder:   python src/07_control.py      (30-60 minutes)
"""

import os
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import figstyle
from parameters import OUTBREAKS
from model import critical_reduction
from fitting import model_parameters, initial_vector
import control as C

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Which fit to use: the main fit (default), or with CONTROL_FIT=community80 the
# community-confined fit (at least 80% of cases in the community; 04_fit_outbreaks.py).
FIT = os.environ.get("CONTROL_FIT", "main")
FIT_FILE = {"main": "fit_estimates.csv", "community80": "fit_community80.csv"}[FIT]
SUFFIX = "" if FIT == "main" else f"_{FIT}"

R0_REF = 15.0
DT = 0.5                                    # time step (days)
HORIZON_DAYS = 1095
PLOT_MONTHS = 12
U1_MAX, U2_MAX = 0.01, 0.5
U1_OBSERVED = -np.log(1 - 0.04 / 0.83) / 365   # SC charter school: 17% -> 21% up to date in a year
WEIGHTS = dict(c_d=0.02, c_q=0.1, eta1=1000.0, eta2=0.1)   # 50 doses or 10 isolation-days = 1 case
DELAYS = list(range(-14, 99, 7))
DOSE_WEIGHTS = [0.002, 0.01, 0.05, 0.1, 0.2, 0.5]
U2_GRID = np.round(np.arange(0, 1.0001, 0.1), 2)


# ---------------------------------------------------------------- set-up
def setup(name):
    e = OUTBREAKS[name]
    fit = pd.read_csv(RESULTS / FIT_FILE).set_index("outbreak").loc[name]
    setting = dict(N_general=e["N1"]["value"], community_size=e["N2"]["value"],
                   N2eff_bounds=(50, e["N2"]["high"]), c22=e["cov2"]["value"])
    par = dict(R0=R0_REF, theta=fit.theta, s1=fit.s1, N2eff=fit.N2eff, I0=fit.I0, k=fit.k,
               m=1.0, tc=0.0, w=7.0, kappa=0.0)
    p = C.prepare(model_parameters(par, setting))
    x0 = initial_vector(par, setting, p)
    data = pd.read_csv(ROOT / "data" / "processed" / "outbreaks_weekly.csv",
                       parse_dates=["week_start"])
    g = data[data.outbreak == name].reset_index(drop=True)
    first_week = g.index[g.cumulative >= 3][0]
    return dict(p=p, x0=x0, par=par, setting=setting, t_detect=7.0 * (first_week + 1),
                T=float(HORIZON_DAYS), start_date=g.week_start[0], fit=fit)


def total_cases(x, p):
    return x[-1, p["ix"]["C1"]] + x[-1, p["ix"]["C2"]]


def simulate_constant(s, start, u1, u2, p=None):
    p = p or s["p"]
    t = np.arange(0, s["T"] + 1e-9, DT)
    on = (t >= start).astype(float)
    x = C.rk4_forward(s["x0"], t, u1 * on, u2 * on, p)
    return t, x, u1 * on, u2 * on


def x_at(state, s):
    """Share of community transmission to block, for the susceptibles left in `state`."""
    p, ix = s["p"], s["p"]["ix"]
    N1, N2 = p["N1"], p["N2"]
    s1 = (state[ix["S1"]] + (1 - C.EPS1) * state[ix["V11"]] + (1 - C.EPS2) * state[ix["V21"]]) / N1
    s2 = (state[ix["S2"]] + (1 - C.EPS1) * state[ix["V12"]] + (1 - C.EPS2) * state[ix["V22"]]) / N2
    return critical_reduction(R0_REF, p["theta"], N1 / (N1 + N2), s1, s2)


# ---------------------------------------------------------------- one outbreak
def analyse(name):
    s = setup(name)
    p = s["p"]
    t_all = np.arange(0, s["T"] + 1e-9, DT)
    zero = np.zeros(len(t_all))
    x_none = C.rk4_forward(s["x0"], t_all, zero, zero, p)
    cases_none = total_cases(x_none, p)
    n_pre = int(np.sum(t_all <= s["t_detect"] + 1e-9))
    x_detect = x_none[n_pre - 1]
    cases_pre = x_detect[p["ix"]["C1"]] + x_detect[p["ix"]["C2"]]
    t = np.arange(s["t_detect"], s["T"] + 1e-9, DT)

    def row(label, x, tt, u1, u2, extra=None):
        o = C.outcomes(x, tt, u1, u2, p)
        c = (cases_pre + o["cases"]) if tt[0] > 0 else total_cases(x, p)
        return {"outbreak": name, "strategy": label, "cases": c, "cases_no_response": cases_none,
                "averted_pct": 100 * (cases_none - c) / cases_none, "doses": o["doses"],
                "doses_wasted": o["doses"] - o["doses_effective"],
                "isolation_days": o["isolation_days"], **(extra or {})}

    # A. optimal strategies ------------------------------------------------
    strat, profiles, conv = [], {}, []
    for label, u1m, u2m in (("vaccination only", U1_MAX, 0.0),
                            ("isolation only", 0.0, U2_MAX),
                            ("both", U1_MAX, U2_MAX)):
        r = C.best_direct_control(x_detect, t, p, WEIGHTS, u1m, u2m)
        on = r["u1"] > 0.01 * U1_MAX
        strat.append(row(label, r["x"], t, r["u1"], r["u2"], {
            "J": r["J"], "converged": r["converged"], "iterations": r["iterations"],
            "J_by_start": "/".join(f"{j:.1f}" for j in r["J_all_starts"]),
            "vaccinate_until_day": float(t[on][-1]) if on.any() else np.nan}))
        profiles[label] = (t, r["u1"], r["u2"], r["x"])
        conv.append({"outbreak": name, "strategy": label, "iterations": r["iterations"],
                     "projected_gradient": r["change"], "converged": r["converged"],
                     "J_by_start": "/".join(f"{j:.2f}" for j in r["J_all_starts"])})
    print(f"[{name}] A done", flush=True)

    # B. required level -------------------------------------------------------
    req = []
    for u2 in U2_GRID:
        tt, x, a1, a2 = simulate_constant(s, s["t_detect"], 0.0, float(u2))
        req.append({"outbreak": name, "u2": u2, "cases": total_cases(x, p),
                    "averted_pct": 100 * (cases_none - total_cases(x, p)) / cases_none})
    req = pd.DataFrame(req)
    req["x_star_start"] = x_at(s["x0"], s)
    req["x_at_detection"] = x_at(x_detect, s)
    req["detection_day"] = s["t_detect"]
    req["cases_by_detection"] = cases_pre
    print(f"[{name}] B done", flush=True)

    # C. timing -----------------------------------------------------------------
    timing = []
    for delay in DELAYS:
        start = max(s["t_detect"] + delay, 1.0)
        for label, u1, u2 in (("vaccination only", U1_MAX, 0.0),
                              ("isolation only", 0.0, U2_MAX),
                              ("both", U1_MAX, U2_MAX)):
            _, x, _, _ = simulate_constant(s, start, u1, u2)
            c = total_cases(x, p)
            timing.append({"outbreak": name, "delay_days": delay, "strategy": label,
                           "cases": c, "averted_pct": 100 * (cases_none - c) / cases_none})
    print(f"[{name}] C done", flush=True)

    # D. realistic scenarios ----------------------------------------------------
    scen = []
    p_pep1 = {**p, "eps_pep": 1.0}
    for label, u1, u2, pp in (
            ("observed uptake (1.4e-4/day)", U1_OBSERVED, 0.0, p),
            ("observed uptake x3", 3 * U1_OBSERVED, 0.0, p),
            ("observed uptake x10", 10 * U1_OBSERVED, 0.0, p),
            ("isolation at rash, all cases found (0.5)", 0.0, 0.5, p),
            ("isolation at rash, 1/3 of cases found", 0.0, 0.5 / 3, p),
            ("isolation at rash, 1/6.5 of cases found", 0.0, 0.5 / 6.5, p),
            ("isolation + quarantine at x* (start)", 0.0, min(1.0, x_at(s["x0"], s) + 0.02), p),
            ("intensive vaccination 0.01/day, PEP 0.83", U1_MAX, 0.0, p),
            ("intensive vaccination 0.01/day, PEP 1.0", U1_MAX, 0.0, p_pep1)):
        tt, x, a1, a2 = simulate_constant(s, s["t_detect"], u1, u2, pp)
        scen.append(row(label, x, tt, a1, a2, {"u1": u1, "u2": u2}))
    print(f"[{name}] D done", flush=True)

    # E. cost weights --------------------------------------------------------
    wrows = []
    for label, change in (("baseline", {}), ("c_d x0.5", {"c_d": 0.01}), ("c_d x2", {"c_d": 0.04}),
                          ("c_q x0.5", {"c_q": 0.05}), ("c_q x2", {"c_q": 0.2}),
                          ("eta1 x0.1", {"eta1": 100.0}), ("eta1 x10", {"eta1": 10000.0}),
                          ("eta2 x0.1", {"eta2": 0.01}), ("eta2 x10", {"eta2": 1.0})):
        w = {**WEIGHTS, **change}
        r = C.best_direct_control(x_detect, t, p, w, U1_MAX, U2_MAX)
        wrows.append(row(label, r["x"], t, r["u1"], r["u2"], {"converged": r["converged"]}))
    print(f"[{name}] E done", flush=True)

    # F. dose frontier (vaccination only) ---------------------------------------
    front = []
    for c_d in DOSE_WEIGHTS:
        r = C.best_direct_control(x_detect, t, p, {**WEIGHTS, "c_d": c_d}, U1_MAX, 0.0)
        front.append(row(f"c_d={c_d}", r["x"], t, r["u1"], r["u2"], {"c_d": c_d}))
    print(f"[{name}] F done", flush=True)

    return dict(name=name, strat=strat, req=req, timing=timing, scen=scen, weights=wrows,
                front=front, conv=conv, profiles=profiles, t_all=t_all, x_none=x_none,
                t_detect=s["t_detect"], start_date=s["start_date"], p=p)


# ---------------------------------------------------------------- main
def main():
    names = list(OUTBREAKS)
    with Pool(processes=3) as pool:
        out = {r["name"]: r for r in pool.map(analyse, names)}

    strat = pd.DataFrame([r for n in names for r in out[n]["strat"]])
    req = pd.concat([out[n]["req"] for n in names], ignore_index=True)
    timing = pd.DataFrame([r for n in names for r in out[n]["timing"]])
    scen = pd.DataFrame([r for n in names for r in out[n]["scen"]])
    weights = pd.DataFrame([r for n in names for r in out[n]["weights"]])
    front = pd.DataFrame([r for n in names for r in out[n]["front"]])
    conv = pd.DataFrame([r for n in names for r in out[n]["conv"]])
    for df, fn in ((strat, "control_strategies"), (req, "control_required"),
                   (timing, "control_timing"), (scen, "control_scenarios"),
                   (weights, "control_weights"), (front, "control_frontier"),
                   (conv, "control_convergence")):
        df.to_csv(RESULTS / f"{fn}{SUFFIX}.csv", index=False)

    prof_rows = []
    for n in names:
        p = out[n]["p"]
        for label, (t, u1, u2, x) in out[n]["profiles"].items():
            new = C.rash_onsets(x, p)
            for i in range(0, len(t), int(round(1 / DT))):
                prof_rows.append({"outbreak": n, "strategy": label, "day": t[i],
                                  "date": (out[n]["start_date"] + pd.Timedelta(days=float(t[i]))).date(),
                                  "u1": u1[i], "u2": u2[i], "new_cases": new[i]})
    pd.DataFrame(prof_rows).to_csv(RESULTS / f"control_profiles{SUFFIX}.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nA. OPTIMAL STRATEGIES FROM DETECTION")
    print(strat[["outbreak", "strategy", "cases_no_response", "cases", "averted_pct", "doses",
                 "doses_wasted", "isolation_days", "vaccinate_until_day", "converged",
                 "J_by_start"]].round(1).to_string(index=False))
    print("\nB. REQUIRED LEVEL")
    print(req.round(3).to_string(index=False))
    print("\nC. TIMING (% averted)")
    for n in names:
        g = timing[timing.outbreak == n].pivot(index="delay_days", columns="strategy",
                                               values="averted_pct")
        print(f"  {n}\n{g.round(1).to_string()}")
    print("\nD. SCENARIOS")
    print(scen[["outbreak", "strategy", "averted_pct", "doses"]].round(1).to_string(index=False))
    print("\nE. COST WEIGHTS (optimal 'both')")
    print(weights[["outbreak", "strategy", "averted_pct", "doses", "isolation_days", "converged"]]
          .round(1).to_string(index=False))
    print("\nF. DOSE FRONTIER")
    print(front[["outbreak", "c_d", "doses", "averted_pct"]].round(1).to_string(index=False))
    print("\nCONVERGENCE")
    print(conv.to_string(index=False))

    if FIT != "main":                       # figures only for the main fit
        print(f"\nSaved results/control_*{SUFFIX}.csv")
        return

    figstyle.apply()
    # ---- figure: optimal controls, first year after the series start
    # Methods: fig_optimal_controls.png
    # 1. Main fits (H1, R0 = 15); staged model with vaccination (u1 <= 0.01/day) and isolation (u2 <= 0.5).
    # 2. Controls from detection, optimised by the forward-backward sweep from 3 starting points.
    # 3. Left: rash onsets per day with no response and under each optimal strategy.
    # 4. Right: the optimal controls of the strategy 'both', as % of their maximum.
    colors = {"vaccination only": "#1f78b4", "isolation only": "#c45a00", "both": "#2a8a4a"}
    fig, axes = plt.subplots(3, 2, figsize=(figstyle.FULL_WIDTH, 6.6), constrained_layout=True)
    for row_axes, n, letters in zip(axes, names, (("a", "b"), ("c", "d"), ("e", "f"))):
        o = out[n]
        p = o["p"]
        day0 = o["start_date"]
        d_all = day0 + pd.to_timedelta(o["t_all"], unit="D")
        row_axes[0].plot(d_all, C.rash_onsets(o["x_none"], p), color=figstyle.GREY, lw=1.6,
                         label="no response")
        for label, (t, u1, u2, x) in o["profiles"].items():
            d = day0 + pd.to_timedelta(t, unit="D")
            row_axes[0].plot(d, C.rash_onsets(x, p), color=colors[label], lw=1.3,
                             label=f"optimal: {label}")
        row_axes[0].axvline(day0 + pd.Timedelta(days=o["t_detect"]), color="black", ls=":", lw=0.8)
        row_axes[0].set_ylabel("new cases per day")
        row_axes[0].set_title(figstyle.OUTBREAK_LABELS[n])
        t, u1, u2, _ = o["profiles"]["both"]
        d = day0 + pd.to_timedelta(t, unit="D")
        row_axes[1].plot(d, 100 * u1 / U1_MAX, color=colors["vaccination only"], lw=1.4,
                         label="vaccination $u_1$")
        row_axes[1].plot(d, 100 * u2 / U2_MAX, color=colors["isolation only"], lw=1.4, ls="--",
                         label="isolation $u_2$")
        row_axes[1].set_ylim(-5, 105)
        row_axes[1].set_ylabel("% of maximum")
        row_axes[1].set_title("optimal controls, strategy 'both'")
        for ax, letter in zip(row_axes, letters):
            ax.set_xlim(day0, day0 + pd.Timedelta(days=30.5 * PLOT_MONTHS))
            loc = mdates.AutoDateLocator(maxticks=6)
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
            figstyle.panel_letter(ax, letter, dx=-0.16)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    axes[0, 1].legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.02, 0.02))
    fig.savefig(FIGURES / "fig_optimal_controls.png")
    plt.close(fig)

    timing_figure(names, req, timing)
    print("\nSaved results/control_*.csv and figures/fig_optimal_controls.png, fig_control_timing.png")


def timing_figure(names, req, timing):
    # ---- figure: required level and timing
    # Methods: fig_control_timing.png
    # 1. Left: cases averted by constant blocking u2 of community transmission from detection;
    #    vertical marks at x* (start of outbreak) for each outbreak.
    # 2. Right: cases averted by the strategy 'both' (u1 = 0.01/day, u2 = 0.5) against its start
    #    relative to detection.
    fig, axes = plt.subplots(1, 2, figsize=(figstyle.FULL_WIDTH, 2.8), constrained_layout=True)
    for n in names:
        col, mk = figstyle.OUTBREAK_COLORS[n], figstyle.OUTBREAK_MARKERS[n]
        g = req[req.outbreak == n]
        axes[0].plot(100 * g.u2, g.averted_pct, marker=mk, ms=3.5, color=col,
                     label=figstyle.OUTBREAK_LABELS[n])
        axes[0].axvline(100 * g.x_star_start.iloc[0], color=col, ls=":", lw=0.9)
        h = timing[(timing.outbreak == n) & (timing.strategy == "both")]
        axes[1].plot(h.delay_days, h.averted_pct, marker=mk, ms=3.5, color=col)
    axes[0].axvline(50, color=figstyle.GREY, lw=0.8)
    axes[0].set_xlabel("transmission blocked from detection, $u_2$ (%)")
    axes[0].set_ylabel("cases averted (%)")
    axes[0].set_title("Cases averted by blocking community transmission")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    axes[1].axvline(0, color="black", ls=":", lw=0.8)
    axes[1].set_xlabel("response start (days after detection)")
    axes[1].set_ylabel("cases averted (%)")
    axes[1].set_title("Each week of delay costs cases")
    for ax, letter in zip(axes, "ab"):
        ax.set_ylim(0, 100)
        figstyle.panel_letter(ax, letter, dx=-0.15)
    fig.savefig(FIGURES / "fig_control_timing.png")
    plt.close(fig)


if __name__ == "__main__":      # required on Windows when using multiprocessing
    if os.environ.get("FIGURES_ONLY"):          # redraw the timing figure from the results files
        figstyle.apply()
        timing_figure(list(OUTBREAKS), pd.read_csv(RESULTS / "control_required.csv"),
                      pd.read_csv(RESULTS / "control_timing.csv"))
    else:
        main()
