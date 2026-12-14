"""
Step 9 -- Check that the numbers printed in the paper match the results files
(version 4).

The tables and key numbers of paper/manuscript.tex are rebuilt here from the
CSV files in results/, formatted as in the paper, and searched for in the
manuscript (and the Supplement, paper/main.tex, whose tables are written
directly from the results by 11_supplement_tables.py).  A line that is not
found means the paper and the code disagree.

Run from the project folder, after scripts 01-08 and 10:
    python src/09_check_paper_numbers.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
TEX = "\n".join((ROOT / "paper" / f).read_text(encoding="utf-8")
                for f in ("manuscript.tex", "main.tex"))
TEX = " ".join(TEX.split())
ORDER = ["west_texas", "upstate_sc", "short_creek"]
results = []


def check(label, text, condition=True):
    text = " ".join(text.split())
    results.append((label, text, bool(condition) and text in TEX))


def comma(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


def p0(x):
    return f"{100 * x:.0f}"


def p1(x):
    return f"{100 * x:.1f}"


# ---------------------------------------------------------------- Table 1
weekly = pd.read_csv(ROOT / "data" / "processed" / "outbreaks_weekly.csv")
for n in ORDER:
    g = weekly[weekly.outbreak == n]
    check(f"data table, {n}", f"& {len(g)} & {int(g.cases.sum())} &")

# ---------------------------------------------------------------- Table 3 (main fits)
e = pd.read_csv(R / "fit_estimates.csv").set_index("outbreak").loc[ORDER]


def row(name, cells):
    return name + " & " + " & ".join(cells) + r"\\"


def ci(q, d):
    return [f"{r[q]:.{d}f} [{r[q + '_lo']:.{d}f}, {r[q + '_hi']:.{d}f}]" for _, r in e.iterrows()]


def cip(q, sup=None):
    out = []
    for i, (_, r) in enumerate(e.iterrows()):
        hi = "100" if r[q + "_hi"] >= 0.9995 else p1(r[q + "_hi"])
        cell = f"{p1(r[q])}\\% [{p1(r[q + '_lo'])}, {hi}]"
        if sup and i == 0:
            cell += sup
        out.append(cell)
    return out


check("fit table, R_v", row(r"$\mathcal R_v$ (start of outbreak)", ci("Rv", 2)))
check("fit table, x*", row(r"Share to block $x^*$", cip("x_star", "$^a$")))
check("fit table, 1-1/Rv", row(r"$1 - 1/\mathcal R_v$", cip("one_minus_inv_Rv")))
check("fit table, c2*", row(r"Two-dose coverage needed $c_2^*$", cip("c2_star")))
check("fit table, R0 theta", row(r"$\mathcal R_0\theta$", ci("R0_theta", 2)))
check("fit table, network", row(r"Network size $N_2$",
      [f"{comma(r.N2eff)} [{comma(r.N2eff_lo)}, {comma(r.N2eff_hi)}]" for _, r in e.iterrows()]))
check("fit table, susceptibles", row(r"Susceptibles in network",
      [f"{comma(r.susceptibles_in_network)} [{comma(r.susceptibles_in_network_lo)}, "
       f"{comma(r.susceptibles_in_network_hi)}]" for _, r in e.iterrows()]))
check("fit table, share", row(r"Modelled share of cases in network",
      [f"{p0(r.community_share)}\\% [{p0(r.community_share_lo)}, {p0(r.community_share_hi)}]"
       for _, r in e.iterrows()]))
check("fit table, cases", row(r"Cases: model / reported",
      [f"{r.predicted_total:.0f} / {r.observed_total:.0f}" for _, r in e.iterrows()]))
check("fit table, k", row(r"Dispersion $k$", [f"{e.k.iloc[0]:.1f}", f"{e.k.iloc[1]:.2f}",
                                                f"{e.k.iloc[2]:.2f}"]))
check("fit table, K11 share", f"In {p1(e.share_K11_at_least_1.iloc[0])}\\% of West Texas replicates")
check("abstract, Rv", f"{e.Rv.iloc[0]:.2f} (95\\% interval {e.Rv_lo.iloc[0]:.2f}--{e.Rv_hi.iloc[0]:.2f}), "
      f"{e.Rv.iloc[1]:.2f} ({e.Rv_lo.iloc[1]:.2f}--{e.Rv_hi.iloc[1]:.2f}) and {e.Rv.iloc[2]:.2f} "
      f"({e.Rv_lo.iloc[2]:.2f}--{e.Rv_hi.iloc[2]:.2f})")
check("abstract, x*", f"$x^*$ of {p0(e.x_star.iloc[0])}\\%, {p0(e.x_star.iloc[1])}\\% and "
      f"{p0(e.x_star.iloc[2])}\\%")

fc = pd.read_csv(R / "fit_checks.csv")
check("fit checks: all converged, seeds agree",
      "less than $10^{-10}$", fc.converged.all() and fc.max_seed_difference.max() < 1e-10)

# ---------------------------------------------------------------- profiles
prof = pd.read_csv(R / "profile_R0.csv")
for n in ORDER:
    g = prof[prof.outbreak == n]
    rng = g.loglik.max() - g.loglik.min()
    if n == "short_creek":
        check("profile, Short Creek", f"changes by {rng:.2f} over the whole range, $\\mathcal R_v$ stays "
              f"between {g.Rv.min():.2f} and {g.Rv.max():.2f} and $x^*$ between "
              f"{p1(g.x_star.min())}\\% and {p1(g.x_star.max())}\\%")
    if n == "upstate_sc":
        check("profile, SC flat", "identical to two decimals", rng < 0.005)
    if n == "west_texas":
        d8 = 2 * (g.loglik.max() - g.loc[g.R0 == 8, "loglik"].iloc[0])
        gx = g.dropna(subset=["x_star"])
        check("profile, Texas", f"($2\\Delta\\ell = {d8:.1f}$)")
        check("profile, Texas range", f"$\\mathcal R_v$ ranges from {g.Rv.min():.2f} to {g.Rv.max():.2f} "
              f"over $\\mathcal R_0 = {g.R0.min():.0f}$--{g.R0.max():.0f} and $x^*$ from "
              f"{p1(gx.x_star.min())}\\% to {p1(gx.x_star.max())}\\% over $\\mathcal R_0 = "
              f"{gx.R0.min():.0f}$--{gx.R0.max():.0f}")
tx = pd.read_csv(R / "texas_coverage_check.csv")
check("Texas coverage", "gave $\\mathcal R_v = " + f"{tx.Rv.iloc[0]:.2f}$, {tx.Rv.iloc[1]:.2f} and "
      f"{tx.Rv.iloc[2]:.2f}")
check("Texas coverage networks", f"from {comma(tx.N2eff.iloc[0])} to {comma(tx.N2eff.iloc[1])} and "
      f"{comma(tx.N2eff.iloc[2])} people")

# ---------------------------------------------------------------- four explanations
tv = pd.read_csv(R / "time_varying_models.csv")
lab = {"H1": "H1 network", "H2": "H2 response", "H3": "H3 both", "H4": "H4 uneven"}
for n in ORDER:
    for _, r in tv[(tv.outbreak == n) & tv.model.isin(list(lab))].iterrows():
        xs = "---$^b$" if np.isnan(r.x_star) else f"{p0(r.x_star)}\\%"
        check(f"tv table {n} {r.model}", f"{lab[r.model]} & ${r.loglik:.2f}$ & {r.dAIC:.1f} & "
              f"{r.Rv:.2f} & {xs} & {p0(r.community_share)}\\%")
lrt = pd.read_csv(R / "lrt_bootstrap.csv")
ps = {(r.outbreak, r.test): r.p_bootstrap for _, r in lrt.iterrows()}
check("LRT p-values", f"$p = {ps[('west_texas', 'H1 vs H3')]:.2f}$ and {ps[('west_texas', 'H2 vs H3')]:.2f} in West "
      f"Texas, {ps[('upstate_sc', 'H1 vs H3')]:.2f} and {ps[('upstate_sc', 'H2 vs H3')]:.2f} in South Carolina, "
      f"and {ps[('short_creek', 'H1 vs H3')]:.2f} and {ps[('short_creek', 'H2 vs H3')]:.2f} at Short Creek")
check("bootstrap p all above 0.1", "no bootstrap likelihood-ratio test rejects", min(ps.values()) > 0.1)
c80 = pd.read_csv(R / "fit_community80.csv").set_index("outbreak")
check("community-confined, Texas", f"costs West Texas {c80.loglik_drop['west_texas']:.1f} in log-likelihood "
      f"and lowers its $\\mathcal R_v$ to {c80.Rv['west_texas']:.2f} and $x^*$ to {p0(c80.x_star['west_texas'])}\\%")
check("community-confined, Short Creek", f"at Short Creek it costs {c80.loglik_drop['short_creek']:.1f}")

# ---------------------------------------------------------------- real time
rt = pd.read_csv(R / "realtime.csv")
def rtr(n, h):
    return rt[(rt.outbreak == n) & (rt.weeks_after_detection == h)].iloc[0]
tx4, sc4, sk8 = rtr("west_texas", 4), rtr("upstate_sc", 4), rtr("short_creek", 8)
check("real time, Texas", f"with {tx4.cases_so_far} cases by date of rash onset in the final data (fewer had been "
      f"reported by then), the West Texas estimate was "
      f"{p0(tx4.x_12)}\\% (95\\% interval {p0(tx4.x_12_lo)}--{p0(tx4.x_12_hi)}\\%; doubling time "
      f"{float(tx4.doubling_days):.1f} days)")
check("real time, SC", f"with {sc4.cases_so_far} cases, it was {p0(sc4.x_12)}\\% ({p0(sc4.x_12_lo)}--"
      f"{p0(sc4.x_12_hi)}\\%)")
check("real time, Short Creek", f"by 8 weeks it gave {p0(sk8.x_12)}\\% ({p0(sk8.x_12_lo)}--{p0(sk8.x_12_hi)}\\%)")
check("real time, GI 15", f"these become {p0(tx4.x_15)}\\%, {p0(sc4.x_15)}\\% and {p0(sk8.x_15)}\\%")
check("real time, R values", f"({tx4.R_12:.2f}, {sc4.R_12:.2f} and {sk8.R_12:.2f})")
check("abstract, real time", f"gave lower bounds of {p0(tx4.x_12)}\\%, {p0(sc4.x_12)}\\% and {p0(sk8.x_12)}\\%")

# ---------------------------------------------------------------- robustness table
oat = pd.read_csv(R / "sensitivity_oat.csv")
ur = pd.read_csv(R / "under_reporting.csv")
dc = pd.read_csv(R / "data_checks.csv")
st = pd.read_csv(R / "stochastic_check.csv").set_index("outbreak")
for n in ORDER:
    g = oat[oat.outbreak == n]
    cell = f"{g.Rv.min():.2f}--{g.Rv.max():.2f} ({p0(g.x_star.min())}--{p0(g.x_star.max())}\\%)"
    check(f"robust, fixed inputs {n}", cell)
u65 = ur[ur.multiplier == 6.5].set_index("outbreak")
check("robust, 6.5x", f"leaves $\\mathcal R_v$ at {u65.Rv['upstate_sc']:.2f} and {u65.Rv['short_creek']:.2f}")
txu = ur[(ur.outbreak == "west_texas") & ur.multiplier.isin([2, 3, 5])]
check("robust, Texas under-reporting", f"lowers $\\mathcal R_v$ to {txu.Rv.min():.2f}--{txu.Rv.max():.2f}")
alt = dc[dc.check.str.contains("only|all Utah")].set_index("outbreak")
for n in ORDER:
    check(f"robust, other series {n}", f"{alt.Rv[n]:.2f} ({p0(alt.x_star[n])}\\%)")
half_up = lambda x: f"{np.floor(x + 0.5):.0f}"
check("stochastic medians", f"(median {half_up(st.median_total_if_established['west_texas'])}, "
      f"{comma(st.median_total_if_established['upstate_sc'])} and "
      f"{half_up(st.median_total_if_established['short_creek'])} cases")

# ---------------------------------------------------------------- control table
def pctc(x):
    return f"{x:.1f}\\%"
for suffix, key in (("", "main"), ("_community80", "c80")):
    sc = pd.read_csv(R / f"control_scenarios{suffix}.csv")
    sg = pd.read_csv(R / f"control_strategies{suffix}.csv")
    globals()[f"sc_{key}"], globals()[f"sg_{key}"] = sc, sg


def ctl(strategy_main, table="sc"):
    cells = []
    for n in ORDER:
        a = globals()[f"{table}_main"]
        b = globals()[f"{table}_c80"]
        va = a[(a.outbreak == n) & (a.strategy == strategy_main)].averted_pct.iloc[0]
        vb = b[(b.outbreak == n) & (b.strategy == strategy_main)].averted_pct.iloc[0]
        cells.append(pctc(va) if n == "upstate_sc" else f"{pctc(va)} ({pctc(vb)})")
    return " & ".join(cells)
for label, strat in (("Vaccination at the observed uptake ($1.4\\times10^{-4}$/day)", "observed uptake (1.4e-4/day)"),
                     ("Vaccination at 10 times the observed uptake", "observed uptake x10"),
                     ("Isolation at rash onset, every case found ($u_2 = 0.5$)", "isolation at rash, all cases found (0.5)"),
                     ("Isolation at rash onset, one case in three found", "isolation at rash, 1/3 of cases found"),
                     ("Isolation at rash onset, one case in 6.5 found", "isolation at rash, 1/6.5 of cases found")):
    check(f"control table: {strat}", f"{label} & {ctl(strat)}")
for label, strat in (("Optimal vaccination only", "vaccination only"), ("Optimal isolation only", "isolation only"),
                     ("Optimal vaccination and isolation", "both")):
    check(f"control table: optimal {strat}", f"{label} & {ctl(strat, 'sg')}")
for suffix in ("", "_community80"):
    tm = pd.read_csv(R / f"control_timing{suffix}.csv")
    tm = tm[tm.strategy == "both"]
    for d in (0, 28):
        for n in ORDER:
            v = tm[(tm.outbreak == n) & (tm.delay_days == d)].averted_pct.iloc[0]
            check(f"timing {suffix or 'main'} {n} day {d}", f"{v:.1f}\\%")
req = pd.read_csv(R / "control_required.csv")
mx = req[(req.outbreak == "west_texas") & (req.u2 == 1.0)].averted_pct.iloc[0]
check("Texas max community response", f"averts more than {mx:.0f}\\%")
obs_max = max(sc_main[sc_main.strategy.str.startswith("observed uptake (")].averted_pct.max(),
              sc_c80[sc_c80.strategy.str.startswith("observed uptake (")].averted_pct.max())
check("observed uptake under 7%", "would have averted under 7\\% of cases", obs_max < 7)
w = pd.read_csv(R / "control_weights.csv")
w80 = pd.read_csv(R / "control_weights_community80.csv")
dev = max(((g.averted_pct - g.averted_pct.iloc[0]).abs().max())
          for df in (w, w80) for _, g in df.groupby("outbreak", sort=False))
check("cost-weight robustness", f"by at most {dev:.1f} percentage points when any cost weight")
cc = pd.read_csv(R / "control_checks.csv")
mc = pd.read_csv(R / "model_checks.csv")
check("checks counts", f"(11 of 11 passed) and of the control code (11 of 11 passed)",
      cc.passed.all() and mc.passed.all() and len(cc) == 11 and len(mc) == 11)

# ---------------------------------------------------------------- step 12 checks
ma = pd.read_csv(R / "models_aicc.csv")
ma["d"] = ma.AICc - ma.groupby("outbreak").AICc.transform("min")
d23 = ma[ma.model.isin(["H2", "H3"])].d
check("AICc range of H2, H3", f"between {d23.min():.1f} and {d23.max():.1f}")
check("AICc prefers H1 or H4", "prefers the explanations without a change in transmission",
      set(ma.loc[ma.groupby("outbreak").AICc.idxmin(), "model"]) <= {"H1", "H4"})
cf = pd.read_csv(R / "model_confusion.csv")
cf["rej"] = cf.LR_H1_H3 > cf.threshold_H1_H3
pw = cf[cf.truth == "H3"].groupby("outbreak").rej.mean()
check("power H1 vs H3", f"rejected H1 in only {p0(pw['west_texas'])}\\%, {p0(pw['upstate_sc'])}\\% and "
      f"{p0(pw['short_creek'])}\\%")
check("abstract power range", f"had power {p0(pw.min())}--{p0(pw.max())}\\%")
tx_cf = cf[cf.outbreak == "west_texas"]
check("Texas AICc never H2/H3", "in West Texas it never chose H2 or H3", not tx_cf.chosen.isin(["H2", "H3"]).any())
hit = cf[cf.truth.isin(["H2", "H3"]) & (cf.chosen == cf.truth)].groupby("outbreak").size() / 25
check("true H2/H3 chosen at most", f"at most {p0(hit.get('upstate_sc', 0))}\\% of South Carolina and "
      f"{p0(hit.get('short_creek', 0))}\\% of Short Creek", True)
rv = pd.read_csv(R / "realtime_validation_summary.csv")
cpl = rv[(rv.scenario == "complete reporting") & rv.outbreak.isin(["upstate_sc", "short_creek"])]
check("rt validation, median error", f"median error was at most {100 * cpl.median_error.abs().max():.1f} percentage")
check("rt validation, coverage", f"in {p1(cpl.coverage_1_1R.min())}--{p1(cpl.coverage_1_1R.max())}\\% of series")
rise = rv[(rv.scenario != "complete reporting") & rv.outbreak.isin(["upstate_sc", "short_creek"])]
check("rt validation, rising reporting", f"inflated the estimate by up to {p0(rise.median_error.max())} points")
txh1 = rv[(rv.outbreak == "west_texas") & (rv.model == "H1") & (rv.scenario == "complete reporting")].iloc[0]
check("rt validation, Texas H1", f"(median {p0(txh1.median_estimate)}\\% against {p0(txh1.true_1_1R)}\\%)")
check("rt validation, Texas H1 x*", f"contained $x^*$ ({p0(txh1.true_x)}\\%) in only {p0(txh1.coverage_x)}\\%")
txo = rv[(rv.outbreak == "west_texas") & (rv.model != "H1") & (rv.scenario == "complete reporting")]
check("rt validation, Texas others", f"it fell {p0(-txo.median_error.max())}--{p0(-txo.median_error.min())} points below")
sc = pd.read_csv(R / "sc_smoothed_models.csv").set_index("model")
tvb = pd.read_csv(R / "time_varying_models.csv")
tvb = tvb[(tvb.outbreak == "upstate_sc") & tvb.model.isin(["H1", "H2", "H3", "H4"])].set_index("model")
mv = (sc.x_star - tvb.x_star).abs().max()
check("SC smoothed range", f"at most {np.ceil(100 * mv):.0f} percentage points ({p0(sc.x_star.min())}--{p0(sc.x_star.max())}\\%)")
ip = pd.read_csv(R / "isolation_post_rash.csv")
check("post-rash isolation within 1 point", "agree to within one percentage point",
      (ip.averted_post_rash_pct - ip.averted_uniform_pct).abs().max() < 1)

# ---------------------------------------------------------------- report
bad = [r for r in results if not r[2]]
for label, text, ok in results:
    print(f"  {'OK  ' if ok else 'MISSING'}  {label}" + ("" if ok else f"\n           expected: {text}"))
print(f"\n{len(results) - len(bad)} of {len(results)} checks passed.")
if bad:
    raise SystemExit(1)
