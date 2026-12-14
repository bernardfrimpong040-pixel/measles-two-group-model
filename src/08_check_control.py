"""
Step 8 -- Checks of the optimal-control code (version 4, staged model).

  1. With no control, the control model reproduces the fitted model's case
     counts (fitting.run_model) for every outbreak.
  2. The compiled model (fastcontrol.py) equals the plain numpy statement
     (control.py): right-hand side, Jacobian, states, adjoints and switching
     functions.
  3. The complex-step Jacobian agrees with central finite differences.
  4. Gradient check: the adjoint's prediction of how J changes when a weekly
     control value is nudged agrees with re-running the model.
  5. Where the forward-backward sweep settles, it and the direct method reach
     the same objective.

Run from the project folder:   python src/08_check_control.py   (about 1 minute)
"""

from pathlib import Path
import importlib

import numpy as np
import pandas as pd

import control as C
import fastcontrol as FC
from fitting import run_model

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
rng = np.random.default_rng(7)
c07 = importlib.import_module("07_control")
W = c07.WEIGHTS


def main():
    rows = []

    def check(name, value, tol, what):
        ok = bool(value <= tol)
        rows.append(dict(check=name, value=value, tolerance=tol, passed=ok, what=what))
        print(f"  {'PASS' if ok else 'FAIL'}  {name:42s} {value:.2e}  (tol {tol:.0e})  {what}")

    print("CONTROL-CODE CHECKS")
    for name in ("west_texas", "upstate_sc", "short_creek"):
        s = c07.setup(name)
        p = s["p"]
        # 1. no control = fitted model
        n_periods = 150                     # long enough for every outbreak to end
        e1, e2 = run_model(s["par"], s["setting"], n_periods)
        t = np.arange(0, 7.0 * n_periods + 1e-9, 0.25)
        z = np.zeros(len(t))
        x = C.rk4_forward(s["x0"], t, z, z, p)
        total = x[-1, p["ix"]["C1"]] + x[-1, p["ix"]["C2"]] - x[0, p["ix"]["C1"]] - x[0, p["ix"]["C2"]]
        check(f"{name}: no control = fitted model", abs(total - (e1.sum() + e2.sum())), 1e-3,
              f"cases {total:.2f} vs {e1.sum() + e2.sum():.2f}")

    s = c07.setup("upstate_sc")
    p = s["p"]
    m, n = p["m"], p["n"]
    prm, wa = FC.pack(p, W)
    # 2. compiled = reference
    xr = np.abs(s["x0"]) + rng.uniform(1, 50, len(s["x0"]))
    ef = ej = 0.0
    for u1, u2 in ((0.0, 0.0), (0.007, 0.3), (0.01, 0.5)):
        out = np.empty(len(xr))
        FC.f(xr, u1, u2, prm, m, n, out)
        ef = max(ef, np.abs(out - C.f(xr, u1, u2, p)).max() / np.abs(out).max())
        J = np.empty((len(xr), len(xr)))
        FC.jac(xr, u1, u2, prm, m, n, J)
        ej = max(ej, np.abs(J - C.jacobian(xr, u1, u2, p)).max() / np.abs(J).max())
    check("compiled f = reference f", ef, 1e-12, "relative, 3 control settings")
    check("analytic Jacobian = complex-step Jacobian", ej, 1e-10, "relative")
    t = np.arange(28, 400, 0.5)
    u1 = 0.005 * (1 + np.sin(t / 30))
    u2 = 0.25 * (1 + np.cos(t / 40))
    xa = C.rk4_forward_reference(s["x0"], t, u1, u2, p)
    xb = C.rk4_forward(s["x0"], t, u1, u2, p)
    la = C.rk4_backward_reference(xa, t, u1, u2, p, W)
    lb = C.rk4_backward(xb, t, u1, u2, p, W)
    sa = C.switching_reference(xa, la, u1, u2, p, W)
    sb = C.switching(xb, lb, u1, u2, p, W)
    check("compiled states = reference", np.abs(xa - xb).max() / np.abs(xa).max(), 1e-12, "relative")
    check("compiled adjoints = reference", np.abs(la - lb).max() / np.abs(la).max(), 1e-10, "relative")
    check("compiled switching = reference",
          max(np.abs(sa[k] - sb[k]).max() / np.abs(sa[k]).max() for k in (0, 1)), 1e-10, "relative")

    # 3. complex step vs finite differences
    J = C.jacobian(xr, 0.004, 0.2, p)
    Jfd = np.empty_like(J)
    for j in range(len(xr)):
        h = 1e-6 * max(1.0, abs(xr[j]))
        e = np.zeros(len(xr))
        e[j] = h
        Jfd[:, j] = (C.f(xr + e, 0.004, 0.2, p) - C.f(xr - e, 0.004, 0.2, p)) / (2 * h)
    check("complex-step Jacobian = finite differences", np.abs(J - Jfd).max() / np.abs(J).max(), 1e-6,
          "relative")

    # 4. gradient check on weekly blocks
    td = np.arange(0, s["t_detect"] + 1e-9, 0.5)
    zd = np.zeros(len(td))
    xd = C.rk4_forward(s["x0"], td, zd, zd, p)[-1]
    t = np.arange(s["t_detect"], 1095 + 1e-9, 0.5)
    block = np.minimum(((t - t[0]) // 7).astype(int), int((t[-1] - t[0]) // 7))
    nb = block.max() + 1
    v = np.concatenate([rng.uniform(0, 0.01, nb), rng.uniform(0, 0.5, nb)])

    def J_of(v):
        a, b = v[:nb][block], v[nb:][block]
        return C.objective(C.rk4_forward(xd, t, a, b, p), t, a, b, p, W)

    a, b = v[:nb][block], v[nb:][block]
    x = C.rk4_forward(xd, t, a, b, p)
    lam = C.rk4_backward(x, t, a, b, p, W)
    a1, a2 = C.switching(x, lam, a, b, p, W)
    wt = np.zeros(len(t))
    wt[:-1] += 0.25
    wt[1:] += 0.25
    g = np.concatenate([np.bincount(block, (a1 + W["eta1"] * a) * wt),
                        np.bincount(block, (a2 + W["eta2"] * b) * wt)])
    worst = 0.0
    for j in (2, 10, 40, 100, nb + 2, nb + 10, nb + 40, nb + 100):
        h = 1e-6 if j < nb else 1e-5
        e = np.zeros_like(v)
        e[j] = h
        fd = (J_of(v + e) - J_of(v - e)) / (2 * h)
        worst = max(worst, abs(g[j] - fd) / max(abs(fd), 1.0))
    check("adjoint gradient = finite differences", worst, 1e-3, "8 weekly control values")

    # 5. sweep vs direct method (Short Creek, isolation only, where the sweep settles)
    s = c07.setup("short_creek")
    p = s["p"]
    td = np.arange(0, s["t_detect"] + 1e-9, 0.5)
    zd = np.zeros(len(td))
    xd = C.rk4_forward(s["x0"], td, zd, zd, p)[-1]
    t = np.arange(s["t_detect"], 1095 + 1e-9, 0.5)
    sw = C.optimal_control(xd, t, p, W, 0.0, 0.5, u2_init=0.5)
    di = C.best_direct_control(xd, t, p, W, 0.0, 0.5)
    check("sweep J = direct-method J (relative)", abs(sw["J"] - di["J"]) / di["J"], 0.01,
          f"sweep {sw['J']:.3f} (converged {sw['converged']}), direct {di['J']:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "control_checks.csv", index=False)
    print(f"\n{out.passed.sum()} of {len(out)} checks passed.  Saved results/control_checks.csv")


if __name__ == "__main__":
    main()
