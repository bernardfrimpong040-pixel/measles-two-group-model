"""
Step 2 -- Numerical checks of the formulas in model.py (staged model, version 4).

  (A) closed-form R_v == spectral radius of F V^{-1}, with F and V built by
      finite-difference Jacobians of the staged ODE terms (no algebra reused)
  (B) limiting cases theta = 1 and theta = 0
  (C) the exact identity x* = h* = 1 - s2*/s2 (share of community
      transmission to block = share of community susceptibles to immunise),
      and 1 - 1/R_v as its limit when the community is a small share
  (D) simulations started just below / just above the critical coverage die
      out / grow, as the threshold theorem predicts
  (E) generation interval: formula vs simulation; Euler-Lotka recovers R
      from the simulated early growth rate
  (F) the compiled fixed-step solver (fastsim) agrees with LSODA

Run:  python src/02_check_reproduction_number.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from model import (layout, rhs, next_generation_matrix, reproduction_number, critical_s2,
                   critical_reduction, effective_susceptibility, initial_state, simulate,
                   generation_interval, R_from_growth, D_LATENT, D_INFECTIOUS,
                   M_LATENT, N_INFECTIOUS)
from fastsim import simulate_edges

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(2026)
rows = []


def record(name, value, tol, note=""):
    ok = bool(value <= tol)
    rows.append(dict(check=name, value=value, tolerance=tol, passed=ok, note=note))
    print(f"  {'PASS' if ok else 'FAIL'}  {name:55s} {value:.2e} (tol {tol:.0e}) {note}")


def numerical_ngm_radius(beta, theta, N1, N2, s1, s2, D_E, D_I, m, n, h=1e-6):
    """F and V for the infected compartments (E and I stages of both groups),
    by finite differences of the new-infection and transition terms."""
    ix = layout(m, n)
    inf = np.concatenate([ix["E1"], ix["I1"], ix["E2"], ix["I2"]])
    p = dict(beta=beta, theta=theta, eps1=0.93, eps2=0.97, N1=N1, N2=N2,
             D_E=D_E, D_I=D_I, m=m, n=n)
    base = np.zeros(ix["size"])
    base[ix["S1"]], base[ix["S2"]] = s1 * N1, s2 * N2       # susceptibles; the rest immune
    base[ix["R1"]], base[ix["R2"]] = (1 - s1) * N1, (1 - s2) * N2

    def split(x):
        y = base.copy()
        y[inf] = x
        d = rhs(0, y, p)
        newi = np.zeros(len(inf))
        # new infections enter the first latent stage: minus the change in S
        newi[list(inf).index(ix["E1"][0])] = -d[ix["S1"]]
        newi[list(inf).index(ix["E2"][0])] = -d[ix["S2"]]
        return newi, newi - d[inf]                            # F-terms, V-terms

    k = len(inf)
    F, V = np.zeros((k, k)), np.zeros((k, k))
    for j in range(k):
        e = np.zeros(k)
        e[j] = h
        fp, vp = split(e)
        fm, vm = split(-e)
        F[:, j], V[:, j] = (fp - fm) / (2 * h), (vp - vm) / (2 * h)
    return max(abs(np.linalg.eigvals(F @ np.linalg.inv(V))))


print("(A) closed form vs numerical next-generation matrix of the staged model, 300 draws")
worst = 0.0
for _ in range(300):
    R0 = rng.uniform(5, 20)
    D_E, D_I = rng.uniform(5, 10), rng.uniform(5, 10)
    theta, p1 = rng.uniform(0, 1), rng.uniform(0.5, 0.99)
    s1, s2 = rng.uniform(0.02, 0.2), rng.uniform(0.05, 0.8)
    N1, N2 = p1 * 1e5, (1 - p1) * 1e5
    analytic = reproduction_number(R0, theta, p1, s1, s2)
    numeric = numerical_ngm_radius(R0 / D_I, theta, N1, N2, s1, s2, D_E, D_I, 4, 4)
    worst = max(worst, abs(analytic - numeric) / numeric)
record("closed-form R_v = numerical NGM radius", worst, 1e-6, "relative, worst of 300")

print("\n(B) limiting cases")
R0, p1, s1, s2 = 12.0, 0.9, 0.05, 0.40
record("no immunity: R_v = R0", abs(reproduction_number(R0, 0.37, p1, 1.0, 1.0) - R0), 1e-10)
record("theta = 1: R_v = max(R0 s1, R0 s2)",
       abs(reproduction_number(R0, 1, p1, s1, s2) - max(R0 * s1, R0 * s2)), 1e-10)
record("theta = 0: R_v = R0 (p1 s1 + p2 s2)",
       abs(reproduction_number(R0, 0, p1, s1, s2) - R0 * (p1 * s1 + (1 - p1) * s2)), 1e-10)
record("theta = 1: critical s2 = 1/R0", abs(critical_s2(R0, 1, p1, s1) - 1 / R0), 1e-10)

print("\n(C) x* = h* identity, and 1 - 1/R_v as the small-community limit")
worst = 0.0
for _ in range(2000):
    R0, theta = rng.uniform(5, 20), rng.uniform(0, 1)
    p1, s1, s2 = rng.uniform(0.5, 0.999), rng.uniform(0.0, 0.06), rng.uniform(0.1, 0.9)
    x = critical_reduction(R0, theta, p1, s1, s2)
    if not np.isfinite(x) or reproduction_number(R0, theta, p1, s1, s2) <= 1:
        continue                     # x* is defined as 0 when R_v <= 1 already
    h = 1 - critical_s2(R0, theta, p1, s1) / s2
    worst = max(worst, abs(x - h))
record("x* = 1 - s2*/s2", worst, 1e-10, "worst of 2000 draws with R_v > 1, K11 < 1")
for p1 in (0.99, 0.999, 0.9999):
    R0, theta, s1, s2 = 15.0, 0.15, 0.0, 0.6
    Rv = reproduction_number(R0, theta, p1, s1, s2)
    x = critical_reduction(R0, theta, p1, s1, s2)
    print(f"    p1 = {p1}: x* = {x:.5f}, 1 - 1/R_v = {1 - 1 / Rv:.5f}")
Rv = reproduction_number(15.0, 0.15, 0.9999, 0.0, 0.6)
record("x* -> 1 - 1/R_v as p2 -> 0 (s1 = 0)",
       abs(critical_reduction(15.0, 0.15, 0.9999, 0.0, 0.6) - (1 - 1 / Rv)), 1e-3, "p2 = 1e-4")

print("\n(D) threshold behaviour in simulation")
R0 = 12.0
p = dict(beta=R0 / D_INFECTIOUS, theta=0.7, eps1=0.93, eps2=0.97, N1=0.9e8, N2=0.1e8)
s1 = effective_susceptibility(0.03, 0.92, p["eps1"], p["eps2"])
c2_star = (1 - critical_s2(R0, p["theta"], 0.9, s1)) / p["eps2"]
trend = {}
for label, c2 in (("below", c2_star - 0.02), ("above", c2_star + 0.02)):
    y0 = initial_state(p["N1"], p["N2"], (0.03, 0.92), (0.0, c2), I0=(0, 10))
    sol = simulate(p, y0, 600, t_eval=[300, 600])
    ix = layout()
    inf = sum(sol.y[j] for g in ("E1", "I1", "E2", "I2") for j in ix[g])
    trend[label] = inf[1] / inf[0]
    print(f"    coverage {c2:.1%} ({label} critical {c2_star:.1%}): infected ratio day 600/300 = {trend[label]:.3f}")
record("below critical coverage: grows", float(trend["below"] <= 1), 0.5)
record("above critical coverage: dies out", float(trend["above"] >= 1), 0.5)

print("\n(E) generation interval and Euler-Lotka")
Tg = generation_interval()
print(f"    formula: T_g = {Tg:.2f} days (latent {D_LATENT}, infectious {D_INFECTIOUS}, "
      f"{M_LATENT}+{N_INFECTIOUS} stages)")
worst = 0.0
for R in (1.6, 2.4, 3.0):
    p = dict(beta=R / D_INFECTIOUS, theta=0.0, eps1=0.93, eps2=0.97, N1=1e9, N2=1e9)
    y0 = initial_state(p["N1"], p["N2"], (0, 0), (0, 0), I0=(1, 1))
    sol = simulate(p, y0, 110, t_eval=[70, 110])          # growth phase, no depletion
    ix = layout()
    I = sum(sol.y[j] for g in ("I1", "I2") for j in ix[g])
    r = np.log(I[1] / I[0]) / 40
    worst = max(worst, abs(R_from_growth(r) - R) / R)
    print(f"    R = {R}: simulated growth r = {r:.4f}/day -> Euler-Lotka R = {R_from_growth(r):.4f}")
record("Euler-Lotka recovers R from simulated growth", worst, 1e-3, "relative")

print("\n(F) compiled RK4 solver vs LSODA")
p = dict(beta=15 / D_INFECTIOUS, theta=0.2, eps1=0.93, eps2=0.97, N1=3e4, N2=1500,
         D_E=D_LATENT, D_I=D_INFECTIOUS, m=M_LATENT, n=N_INFECTIOUS)
y0 = initial_state(p["N1"], p["N2"], (0.0, 0.94), (0.0, 0.3), I0=(0, 3))
ix = layout()
edges = np.arange(0, 7 * 52 + 1, 7.0)
sol = simulate(p, y0, edges[-1], t_eval=edges)
ref = np.diff(sol.y[ix["C1"]] + sol.y[ix["C2"]])
Y = simulate_edges(p, y0, 52, 7.0)
fast = np.diff(Y[:, ix["C1"]] + Y[:, ix["C2"]])
record("fastsim weekly onsets = LSODA", np.abs(fast - ref).max(), 1e-2,
       f"cases per week, total {ref.sum():.1f}")

out = pd.DataFrame(rows)
out.to_csv(ROOT / "results" / "model_checks.csv", index=False)
print(f"\n{out.passed.sum()} of {len(out)} checks passed.  Saved results/model_checks.csv")
