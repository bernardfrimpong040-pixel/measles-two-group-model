"""
Step 11 -- LaTeX tables for the Supplementary Document, written straight from
the results files, so that no number is copied by hand.

Output: tables/*.tex (one file per table, \\input by paper/main.tex)

Run from the project folder:   python src/11_supplement_tables.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "tables"
OUT.mkdir(exist_ok=True)

NAMES = ["west_texas", "upstate_sc", "short_creek"]
LAB = {"west_texas": "West Texas", "upstate_sc": "Upstate SC", "short_creek": "Short Creek"}


def pct(x, d=1):
    return "---" if pd.isna(x) else f"{100 * x:.{d}f}\\%"


def num(x, d=2):
    return "---" if pd.isna(x) else f"{x:,.{d}f}".replace(",", "{,}")


def esc(text):
    """Plain-text labels from the results files, made safe for LaTeX."""
    text = str(text).replace("%", "\\%").replace("T_g", "$T_g$").replace("x*", "$x^*$")
    for k in ("x10", "x3", "x2", "x5"):
        text = text.replace(" " + k, " $\\times$" + k[1:])
    return text


def write(name, header, rows, colspec, caption=None):
    lines = ["\\begin{adjustbox}{max width=\\linewidth}", f"\\begin{{tabular}}{{{colspec}}}",
             "\\toprule", header + "\\\\", "\\midrule"]
    lines += rows
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{adjustbox}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def block_rows(df, fmt, group="outbreak"):
    rows = []
    for i, n in enumerate(NAMES):
        g = df[df[group] == n]
        if i:
            rows.append("\\midrule")
        for j, (_, r) in enumerate(g.iterrows()):
            rows.append((LAB[n] if j == 0 else "") + " & " + fmt(r) + "\\\\")
    return rows


# S: R0 profile
prof = pd.read_csv(RES / "profile_R0.csv")
prof["drop2"] = 0.0
for n in NAMES:
    g = prof.outbreak == n
    prof.loc[g, "drop2"] = 2 * (prof.loc[g, "loglik"].max() - prof.loc[g, "loglik"])
write("tab_profile", "Outbreak & $\\mathcal R_0$ & $2\\Delta\\ell$ & $\\theta$ & $s_1$ & "
      "$\\mathcal R_v$ & $x^*$ & $1-1/\\mathcal R_v$ & Network",
      block_rows(prof, lambda r: f"{r.R0:.0f} & {r.drop2:.2f} & {r.theta:.3f} & {r.s1:.3f} & "
                 f"{r.Rv:.2f} & {pct(r.x_star)} & {pct(r.one_minus_inv_Rv)} & {num(r.N2eff, 0)}"),
      "@{}lrrrrrrrr@{}")

# S: Texas coverage
tx = pd.read_csv(RES / "texas_coverage_check.csv")
write("tab_texas", "Assumed coverage & $\\hat\\ell$ & $\\mathcal R_v$ & $x^*$ & $c_2^*$ & Network & "
      "Susceptibles in network",
      [f"{pct(r.c22_assumed, 0)} & {r.loglik:.2f} & {r.Rv:.2f} & {pct(r.x_star)} & {pct(r.c2_star)} & "
       f"{num(r.N2eff, 0)} & {num(r.susceptibles_in_network, 0)}\\\\" for _, r in tx.iterrows()],
      "@{}lrrrrrr@{}")

# S: four explanations, all fitted values
tv = pd.read_csv(RES / "time_varying_models.csv")
write("tab_tv", "Outbreak & Model & $\\hat\\ell$ & $q$ & AIC & $\\theta$ & $s_1$ & $N_2$ & $k$ & $\\alpha$ & "
      "$t_c$ & $w$ & $\\kappa$ & $\\mathcal R_v$ & $x^*$ & Share & At bound",
      block_rows(tv, lambda r: f"{r.model} & {r.loglik:.2f} & {r.n_free:.0f} & {r.AIC:.1f} & "
                 f"{r.theta:.3f} & {r.s1:.3f} & {num(r.N2eff, 0)} & {num(r.k, 2)} & "
                 f"{'---' if r.m == 1 else f'{r.m:.2f}'} & "
                 f"{'---' if pd.isna(r.change_date) else r.change_date} & "
                 f"{'---' if pd.isna(r.w) else f'{r.w:.0f}'} & "
                 f"{'---' if r.kappa == 0 else f'{r.kappa:.1f}'} & {r.Rv:.2f} & {pct(r.x_star, 0)} & "
                 f"{pct(r.community_share, 0)} & {r.at_bound.replace('_', ' ') if isinstance(r.at_bound, str) else '---'}"),
      "@{}llrrrrrrrrlrrrrrl@{}")

lrt = pd.read_csv(RES / "lrt_bootstrap.csv")
write("tab_lrt", "Outbreak & Test & Observed LR & 95\\% point of bootstrap LR & $p$ & Replicates",
      [f"{LAB[r.outbreak]} & {r.test} & {r.LR_observed:.2f} & {r.LR_boot_95:.2f} & "
       f"{r.p_bootstrap:.3f} & {r.B:.0f}\\\\" for _, r in lrt.iterrows()], "@{}llrrrr@{}")

c80 = pd.read_csv(RES / "fit_community80.csv")
write("tab_c80", "Outbreak & $\\hat\\ell$ & Drop & $\\theta$ & $s_1$ & $N_2$ & $k$ & $\\mathcal R_v$ & "
      "$x^*$ & Share & Cases (model)",
      [f"{LAB[r.outbreak]} & {r.loglik:.2f} & {r.loglik_drop:.2f} & {r.theta:.3f} & {r.s1:.3f} & "
       f"{num(r.N2eff, 0)} & {r.k:.2f} & {r.Rv:.2f} & {pct(r.x_star)} & {pct(r.community_share, 0)} & "
       f"{num(r.predicted_total, 0)}\\\\" for _, r in c80.iterrows()], "@{}lrrrrrrrrrr@{}")

# S: real time
rt = pd.read_csv(RES / "realtime.csv")
def rt_fmt(r):
    dbl = "---" if not np.isfinite(float(r.doubling_days)) or float(r.doubling_days) < 0 else f"{float(r.doubling_days):.1f}"
    return (f"{r.weeks_after_detection:.0f} & {r.data_up_to} & {r.cases_so_far:.0f} & {dbl} & "
            f"{r.R_12:.2f} [{r.R_12_lo:.2f}, {r.R_12_hi:.2f}] & {pct(r.x_12, 0)} [{pct(r.x_12_lo, 0)}, "
            f"{pct(r.x_12_hi, 0)}] & {pct(r.x_15, 0)}")
write("tab_realtime", "Outbreak & Weeks & Data to & Cases & Doubling (d) & $\\mathcal R$ ($T_g$ 12 d) & "
      "$1-1/\\mathcal R$ & $1-1/\\mathcal R$ ($T_g$ 15 d)", block_rows(rt, rt_fmt), "@{}lrlrrlll@{}")

# S: sensitivity
oat = pd.read_csv(RES / "sensitivity_oat.csv")
write("tab_oat", "Outbreak & Scenario & $\\mathcal R_v$ & $x^*$ & $1-1/\\mathcal R_v$ & Network & "
      "Susceptibles",
      block_rows(oat, lambda r: f"{esc(r.scenario)} & {r.Rv:.2f} & {pct(r.x_star)} & "
                 f"{pct(r.one_minus_inv_Rv)} & {num(r.N2eff, 0)} & {num(r.susceptibles_in_network, 0)}"),
      "@{}llrrrrr@{}")
ur = pd.read_csv(RES / "under_reporting.csv")
write("tab_under", "Outbreak & Multiplier & $\\mathcal R_v$ & $x^*$ & $1-1/\\mathcal R_v$ & Network & "
      "Share in community",
      block_rows(ur, lambda r: f"{r.multiplier:g} & {r.Rv:.2f} & {pct(r.x_star)} & "
                 f"{pct(r.one_minus_inv_Rv)} & {num(r.N2eff, 0)} & {pct(r.community_share, 0)}"),
      "@{}lrrrrrr@{}")
dc = pd.read_csv(RES / "data_checks.csv")
write("tab_datachecks", "Outbreak & Check & Cases & $\\mathcal R_v$ & $x^*$ & Network & Share in community",
      block_rows(dc, lambda r: f"{esc(r.check)} & {r.cases_total:.0f} & {r.Rv:.2f} & {pct(r.x_star)} & "
                 f"{num(r.N2eff, 0)} & {pct(r.community_share, 0)}"),
      "@{}llrrrrr@{}")
st = pd.read_csv(RES / "stochastic_check.csv")
write("tab_stoch", "Outbreak & Deterministic total & Runs dying out ($<20$ cases) & Median if established & "
      "5--95\\% if established",
      [f"{LAB[r.outbreak]} & {r.deterministic_total:.0f} & {pct(r.share_dying_out_below_20, 0)} & "
       f"{np.floor(r.median_total_if_established + 0.5):.0f} & {r.p05_total_if_established:.0f}--"
       f"{r.p95_total_if_established:.0f}\\\\" for _, r in st.iterrows()], "@{}lrrrr@{}")
el = pd.read_csv(RES / "elasticities.csv")
write("tab_elast", "Outbreak & Parameter & Elasticity of $\\mathcal R_v$ & Elasticity of $x^*$",
      block_rows(el, lambda r: f"{r.parameter.replace('theta', '$\\theta$').replace('R0', '$\\mathcal R_0$')} & "
                 f"{r.index_Rv:.3f} & {r.index_x_star:.3f}"), "@{}llrr@{}")

# S: checks
for fn, name in (("model_checks.csv", "tab_modelchecks"), ("control_checks.csv", "tab_controlchecks")):
    ch = pd.read_csv(RES / fn)
    write(name, "Check & Value & Tolerance & Result",
          [f"{r.check.replace('_', ' ').replace('>', '$>$')} & {r.value:.1e} & {r.tolerance:.0e} & "
           f"{'pass' if r.passed else 'FAIL'}\\\\" for _, r in ch.iterrows()], "@{}lrrl@{}")

# S: control
WEIGHT_LABEL = {"baseline": "baseline"}
for key, tex in (("c_d", "$c_d$"), ("c_q", "$c_q$"), ("eta1", "$\\eta_1$"), ("eta2", "$\\eta_2$")):
    for f in ("0.1", "0.5", "2", "10"):
        WEIGHT_LABEL[f"{key} x{f}"] = f"{tex} $\\times$ {f}"
for suffix, name in (("", "main"), ("_community80", "c80")):
    sg = pd.read_csv(RES / f"control_strategies{suffix}.csv")
    write(f"tab_strat_{name}", "Outbreak & Strategy & Cases & Averted & Doses & Wasted & "
          "Isolation person-days & $J$ (3 starts)",
          block_rows(sg, lambda r: f"{r.strategy} & {r.cases:.0f} & {r.averted_pct:.1f}\\% & "
                     f"{r.doses:.0f} & {r.doses_wasted:.0f} & {r.isolation_days:.0f} & {r.J_by_start}"),
          "@{}llrrrrrl@{}")
    sc = pd.read_csv(RES / f"control_scenarios{suffix}.csv")
    write(f"tab_scen_{name}", "Outbreak & Constant response from detection & Averted & Doses",
          block_rows(sc, lambda r: f"{esc(r.strategy)} & {r.averted_pct:.1f}\\% & {r.doses:.0f}"),
          "@{}llrr@{}")
    wt = pd.read_csv(RES / f"control_weights{suffix}.csv")
    write(f"tab_weights_{name}", "Outbreak & Weights & Averted & Doses & Isolation person-days",
          block_rows(wt, lambda r: f"{WEIGHT_LABEL.get(r.strategy, r.strategy)} & "
                     f"{r.averted_pct:.1f}\\% & {r.doses:.0f} & {r.isolation_days:.0f}"),
          "@{}llrrr@{}")
    tm = pd.read_csv(RES / f"control_timing{suffix}.csv")
    tm = tm[tm.delay_days.isin([-14, -7, 0, 7, 14, 28, 42, 56, 84])]
    pv = tm.pivot_table(index=["outbreak", "delay_days"], columns="strategy", values="averted_pct").reset_index()
    write(f"tab_timing_{name}", "Outbreak & Start (days after detection) & Vaccination & Isolation & Both",
          block_rows(pv, lambda r: f"{r.delay_days:.0f} & {r['vaccination only']:.1f}\\% & "
                     f"{r['isolation only']:.1f}\\% & {r['both']:.1f}\\%"), "@{}lrrrr@{}")

# S: reviewer checks (step 12)
if (RES / "models_aicc.csv").exists():
    ma = pd.read_csv(RES / "models_aicc.csv")
    ma["dAICc"] = ma.AICc - ma.groupby("outbreak").AICc.transform("min")
    write("tab_aicc", "Outbreak & Model & $\\hat\\ell$ & $q$ & AIC & AICc & $\\Delta$AICc",
          block_rows(ma, lambda r: f"{r.model} & {r.loglik:.2f} & {r.q:.0f} & {r.AIC:.1f} & "
                     f"{r.AICc:.1f} & {r.dAICc:.1f}"), "@{}llrrrrr@{}")

    conf = pd.read_csv(RES / "model_confusion.csv")
    conf["reject"] = conf.LR_H1_H3 > conf.threshold_H1_H3
    tab =(conf.groupby(["outbreak", "truth"]).agg(n=("chosen", "size"),
           H1=("chosen", lambda c: (c == "H1").mean()), H2=("chosen", lambda c: (c == "H2").mean()),
           H3=("chosen", lambda c: (c == "H3").mean()), H4=("chosen", lambda c: (c == "H4").mean()),
           reject=("reject", "mean")).reset_index())
    write("tab_confusion", "Outbreak & Data simulated from & Data sets & Chosen H1 & H2 & H3 & H4 & "
          "LR test rejects H1",
          block_rows(tab, lambda r: f"{r.truth} & {r.n:.0f} & {pct(r.H1, 0)} & {pct(r.H2, 0)} & "
                     f"{pct(r.H3, 0)} & {pct(r.H4, 0)} & {pct(r.reject, 0)}"), "@{}llrrrrrr@{}")

if (RES / "realtime_validation_summary.csv").exists():
    rv = pd.read_csv(RES / "realtime_validation_summary.csv")
    rv["scen"] = rv.scenario.map({"complete reporting": "complete",
                                  "reporting rises 30% to 100%": "rising"})
    write("tab_rtval", "Outbreak & Model & Reporting & Estimable & Median estimate & True $1-1/\\mathcal R_v$ & "
          "True $x^*$ & Covers $1-1/\\mathcal R_v$ & Covers $x^*$",
          block_rows(rv, lambda r: f"{r.model} & {r.scen} & {pct(r.share_estimable, 0)} & "
                     f"{pct(r.median_estimate, 0)} & {pct(r.true_1_1R, 0)} & {pct(r.true_x, 0)} & "
                     f"{pct(r.coverage_1_1R, 0)} & {'---' if pd.isna(r.true_x) else pct(r.coverage_x, 0)}"), "@{}lllrrrrrr@{}")

if (RES / "sc_smoothed_models.csv").exists():
    scs = pd.read_csv(RES / "sc_smoothed_models.csv")
    scs["dAICc"] = scs.AICc - scs.AICc.min()
    write("tab_scsmooth", "Model & $\\hat\\ell$ & $q$ & AICc & $\\Delta$AICc & $\\mathcal R_v$ & $x^*$ & Share",
          [f"{r.model} & {r.loglik:.2f} & {r.q:.0f} & {r.AICc:.1f} & {r.dAICc:.1f} & {r.Rv:.2f} & "
           f"{pct(r.x_star, 0)} & {pct(r.community_share, 0)}\\\\" for _, r in scs.iterrows()],
          "@{}lrrrrrrr@{}")

if (RES / "isolation_post_rash.csv").exists():
    ip = pd.read_csv(RES / "isolation_post_rash.csv")
    write("tab_postrash", "Outbreak & Isolation from detection & Averted (half of all stages) & "
          "Averted (post-rash stages only)",
          block_rows(ip, lambda r: f"{esc(r.isolation)} & {r.averted_uniform_pct:.1f}\\% & "
                     f"{r.averted_post_rash_pct:.1f}\\%"), "@{}llrr@{}")

print("Wrote", len(list(OUT.glob("*.tex"))), "tables to", OUT)
