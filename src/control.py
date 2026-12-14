"""
The staged two-group model with two controls in the community network, and an
optimal-control solver (Pontryagin's maximum principle, forward-backward sweep).

Controls (both act only in the community network, group 2)
  u1(t)  catch-up vaccination: unvaccinated community members who are not
         known to be infectious receive a first MMR dose at rate u1 per day.
         Doses to susceptibles (S2 -> V12) protect with efficacy eps1 = 0.93.
         Doses to people in the first latent stage (infected within about the
         last 2 days) act as post-exposure prophylaxis: a share eps_pep of them
         is protected and leaves the infection chain (E2,1 -> R2).  A 2025
         systematic review (Vaccine 47:126706) reports effectiveness of
         83.4-100% across studies; eps_pep = 0.83 is the main value.
         Doses to later latent stages and to recovered people are wasted.
  u2(t)  isolation and quarantine: the share of community infectiousness
         removed (0 = none, 1 = all).  Isolating every case at rash onset
         removes at most 0.5 (2 of the 4 infectious stages come after the
         rash); with only a share rho of cases found, at most 0.5 * rho.
         Values above that need quarantine of exposed contacts.

Doses are counted explicitly.  A campaign cannot tell who is susceptible, so it
reaches every unvaccinated community member who is not currently infectious:
    U = S2 + E2 (all stages) + R2.

Objective (minimised over the response period [t0, T]):
    J = integral of [ rash onsets per day (both groups)
                      + c_d u1 U            (doses; c_d = cases one dose is "worth")
                      + c_q u2 I2           (isolation person-days)
                      + eta1/2 u1^2 + eta2/2 u2^2 ] dt
The quadratic terms are the effort of keeping a programme running at
intensity u; unlike version 3 they do not vanish when cases do, so the optimal
controls are scaled back as cases fall.  (Because the model is deterministic, a
suppressed outbreak keeps susceptibles it could infect, so some isolation stays
on late in the horizon.)

The state vector has the layout of model.layout().

Solvers: optimal_control is the forward-backward sweep (Lenhart & Workman 2007);
in some combined problems it cycles between solutions, so the analysis uses
optimal_control_direct: controls held constant over each week, J minimised by
L-BFGS-B with the gradient from the same adjoint equations (checked against
finite differences in 08_check_control.py).
"""

import numpy as np

from model import layout, D_LATENT, D_INFECTIOUS, M_LATENT, N_INFECTIOUS
import fastcontrol as FC

EPS1, EPS2 = 0.93, 0.97
EPS_PEP = 0.83


def prepare(p):
    """Add the layout and stage rates to a model-parameter dict (once)."""
    q = dict(p)
    q.setdefault("m", M_LATENT)
    q.setdefault("n", N_INFECTIOUS)
    q.setdefault("D_E", D_LATENT)
    q.setdefault("D_I", D_INFECTIOUS)
    q.setdefault("eps_pep", EPS_PEP)
    q["ix"] = layout(q["m"], q["n"])
    q["rE"], q["rI"] = q["m"] / q["D_E"], q["n"] / q["D_I"]
    return q


# ---------------------------------------------------------------- the model
def f(x, u1, u2, p):
    """Right-hand side dx/dt.  Works for real or complex x, and for x of
    shape (d,) or (d, k) (k copies at once), which the Jacobian uses."""
    ix, m, n, rE, rI = p["ix"], p["m"], p["n"], p["rE"], p["rI"]
    N1, N2 = p["N1"], p["N2"]
    N = N1 + N2
    beta, theta = p["beta"], p["theta"]
    I1 = x[ix["I1"]].sum(axis=0)
    iso = p.get("iso_from", 0)                     # first isolated infectious stage
    I2s = x[ix["I2"]]
    I2e = I2s[:iso].sum(axis=0) + (1 - u2) * I2s[iso:].sum(axis=0)   # left after isolation
    lam1 = beta * (theta * I1 / N1 + (1 - theta) * (I1 + I2e) / N)
    lam2 = beta * (theta * I2e / N2 + (1 - theta) * (I1 + I2e) / N)

    out = np.zeros_like(x)
    for k, lam in ((1, lam1), (2, lam2)):
        S, V1, V2 = x[ix[f"S{k}"]], x[ix[f"V1{k}"]], x[ix[f"V2{k}"]]
        E, I = x[ix[f"E{k}"]], x[ix[f"I{k}"]]
        uk = u1 if k == 2 else 0.0
        new_inf = lam * (S + (1 - EPS1) * V1 + (1 - EPS2) * V2)
        out[ix[f"S{k}"]] = -lam * S - uk * S
        out[ix[f"V1{k}"]] = uk * S - (1 - EPS1) * lam * V1
        out[ix[f"V2{k}"]] = -(1 - EPS2) * lam * V2
        flowE = rE * E
        dE = -flowE
        dE[0] = dE[0] + new_inf
        dE[1:] = dE[1:] + flowE[:-1]
        pep = uk * p["eps_pep"] * E[0]               # post-exposure prophylaxis
        dE[0] = dE[0] - pep
        flowI = rI * I
        dI = -flowI
        dI[0] = dI[0] + flowE[-1]
        dI[1:] = dI[1:] + flowI[:-1]
        out[ix[f"E{k}"]] = dE
        out[ix[f"I{k}"]] = dI
        out[ix[f"R{k}"]] = flowI[-1] + pep
        out[ix[f"C{k}"]] = flowI[n // 2 - 1]       # rash onsets
    return out


def jacobian(x, u1, u2, p, h=1e-20):
    """d f / d x by the complex-step method: J e_j = Im f(x + i h e_j) / h,
    exact to machine precision."""
    X = x[:, None] + 1j * h * np.eye(len(x))
    return np.imag(f(X, u1, u2, p)) / h


def unvaccinated_reached(x, p):
    """U = S2 + E2 + R2: everyone a campaign would vaccinate."""
    ix = p["ix"]
    return x[..., ix["S2"]] + x[..., ix["E2"]].sum(axis=-1) + x[..., ix["R2"]]


def infectious2(x, p):
    return x[..., p["ix"]["I2"]].sum(axis=-1)


def rash_onsets(x, p):
    """New rash onsets per day in both groups."""
    ix, n = p["ix"], p["n"]
    return p["rI"] * (x[..., ix["I1"][n // 2 - 1]] + x[..., ix["I2"][n // 2 - 1]])


# ---------------------------------------------------------------- integration
def rk4_forward_reference(x0, t, u1, u2, p):
    """Classical 4th-order Runge-Kutta on the grid t; controls given on the
    same grid (linear interpolation at the half step)."""
    x = np.empty((len(t), len(x0)))
    x[0] = x0
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        m1, m2 = 0.5 * (u1[i] + u1[i + 1]), 0.5 * (u2[i] + u2[i + 1])
        k1 = f(x[i], u1[i], u2[i], p)
        k2 = f(x[i] + dt / 2 * k1, m1, m2, p)
        k3 = f(x[i] + dt / 2 * k2, m1, m2, p)
        k4 = f(x[i] + dt * k3, u1[i + 1], u2[i + 1], p)
        x[i + 1] = x[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def running_cost(x, u1, u2, p, w):
    """Integrand of J at every grid point (x has shape (n_t, d))."""
    return (rash_onsets(x, p)
            + w["c_d"] * u1 * unvaccinated_reached(x, p)
            + w["c_q"] * u2 * infectious2(x, p)
            + 0.5 * w["eta1"] * u1 ** 2 + 0.5 * w["eta2"] * u2 ** 2)


def objective(x, t, u1, u2, p, w):
    """J by the trapezoidal rule."""
    return np.trapezoid(running_cost(x, u1, u2, p, w), t)


def adjoint_rhs(lam, x, u1, u2, p, w):
    """d lambda / dt = - dH/dx = - dL/dx - J_f(x)^T lambda."""
    ix, n = p["ix"], p["n"]
    dL = np.zeros(len(x))
    dL[ix["I1"][n // 2 - 1]] += p["rI"]
    dL[ix["I2"][n // 2 - 1]] += p["rI"]
    dose = w["c_d"] * u1                        # d L / d U
    dL[ix["S2"]] += dose
    dL[ix["E2"]] += dose
    dL[ix["R2"]] += dose
    dL[ix["I2"]] += w["c_q"] * u2
    return -dL - jacobian(x, u1, u2, p).T @ lam


def rk4_backward_reference(x, t, u1, u2, p, w):
    """Solve the adjoint equations backwards from lambda(T) = 0."""
    lam = np.zeros_like(x)
    for i in range(len(t) - 1, 0, -1):
        dt = t[i] - t[i - 1]
        xm = 0.5 * (x[i] + x[i - 1])
        m1, m2 = 0.5 * (u1[i] + u1[i - 1]), 0.5 * (u2[i] + u2[i - 1])
        k1 = adjoint_rhs(lam[i], x[i], u1[i], u2[i], p, w)
        k2 = adjoint_rhs(lam[i] - dt / 2 * k1, xm, m1, m2, p, w)
        k3 = adjoint_rhs(lam[i] - dt / 2 * k2, xm, m1, m2, p, w)
        k4 = adjoint_rhs(lam[i] - dt * k3, x[i - 1], u1[i - 1], u2[i - 1], p, w)
        lam[i - 1] = lam[i] - dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return lam


# ---------------------------------------------------------------- fast versions
# The functions above are the plain statement of the method.  The sweep calls
# them thousands of times, so it uses the same equations compiled with numba
# (fastcontrol.py); 08_check_control.py checks that the two agree.
def rk4_forward(x0, t, u1, u2, p):
    return FC.forward(np.asarray(x0, float), np.asarray(t, float), np.asarray(u1, float),
                      np.asarray(u2, float), FC.pack(p), p["m"], p["n"])


def rk4_backward(x, t, u1, u2, p, w):
    prm, wa = FC.pack(p, w)
    return FC.backward(x, np.asarray(t, float), np.asarray(u1, float), np.asarray(u2, float),
                       prm, wa, p["m"], p["n"])


def switching(x, lam, u1, u2, p, w):
    prm, wa = FC.pack(p, w)
    return FC.switching(x, lam, np.asarray(u1, float), np.asarray(u2, float), prm, wa,
                        p["m"], p["n"])


# ---------------------------------------------------------------- optimality
def switching_reference(x, lam, u1, u2, p, w):
    """The parts of dH/du that do not involve the eta terms (f is linear in u1
    and u2, so df/du = f(u=1) - f(u=0)):
        dH/du1 = a1 + eta1 u1,   dH/du2 = a2 + eta2 u2."""
    a1 = np.empty(len(x))
    a2 = np.empty(len(x))
    U = unvaccinated_reached(x, p)
    I2 = infectious2(x, p)
    for i in range(len(x)):
        df1 = f(x[i], 1.0, u2[i], p) - f(x[i], 0.0, u2[i], p)
        df2 = f(x[i], u1[i], 1.0, p) - f(x[i], u1[i], 0.0, p)
        a1[i] = w["c_d"] * U[i] + lam[i] @ df1
        a2[i] = w["c_q"] * I2[i] + lam[i] @ df2
    return a1, a2


def optimal_control(x0, t, p, w, u1_max, u2_max, max_iter=1500, tol=1e-5, relax=0.5,
                    u1_init=0.0, u2_init=0.0):
    """Forward-backward sweep (Lenhart & Workman 2007).
    Repeat: states forward -> adjoints backward -> controls from the
    optimality condition, until the controls stop changing.  The new controls
    are mixed with the old ones (weight 'relax' on the old); when the change
    grows from one iteration to the next (the sweep oscillates near a switch)
    the mixing weight is raised towards 0.95.  Returns the history of the
    relative change, so convergence can be reported."""
    u1 = np.full(len(t), float(u1_init))
    u2 = np.full(len(t), float(u2_init))
    history = []
    for it in range(1, max_iter + 1):
        x = rk4_forward(x0, t, u1, u2, p)
        lam = rk4_backward(x, t, u1, u2, p, w)
        a1, a2 = switching(x, lam, u1, u2, p, w)
        new1 = np.clip(-a1 / w["eta1"], 0, u1_max)
        new2 = np.clip(-a2 / w["eta2"], 0, u2_max)
        change = (np.abs(new1 - u1).sum() / max(np.abs(new1).sum(), 1e-12)
                  + np.abs(new2 - u2).sum() / max(np.abs(new2).sum(), 1e-12))
        if history and change > history[-1]:
            relax = min(0.95, relax + 0.05)
        history.append(change)
        u1 = relax * u1 + (1 - relax) * new1
        u2 = relax * u2 + (1 - relax) * new2
        if change < tol:
            break
    x = rk4_forward(x0, t, u1, u2, p)
    lam = rk4_backward(x, t, u1, u2, p, w)
    return dict(u1=u1, u2=u2, x=x, lam=lam, J=objective(x, t, u1, u2, p, w),
                iterations=it, converged=change < tol, change=change, history=history,
                relax=relax)


def best_optimal_control(x0, t, p, w, u1_max, u2_max):
    """The problem is NOT convex: a weak response only delays infections,
    while a strong one prevents them, so 'do nothing' can be a local optimum
    even when 'act strongly' is far better.  We therefore start the sweep from
    no control, half the maximum, and the maximum, and keep the lowest J."""
    runs = [optimal_control(x0, t, p, w, u1_max, u2_max,
                            u1_init=frac * u1_max, u2_init=frac * u2_max)
            for frac in (0.0, 0.5, 1.0)]
    best = min(runs, key=lambda r: r["J"])
    best["J_all_starts"] = [r["J"] for r in runs]
    return best


def optimal_control_direct(x0, t, p, w, u1_max, u2_max, block_days=7.0, u1_init=0.0,
                           u2_init=0.0, maxiter=3000):
    """Direct method, used where the sweep cycles instead of settling: the
    controls are held constant over blocks of block_days (a weekly programme
    decision), and J is minimised over the block values within their bounds by
    L-BFGS-B.  The gradient comes from the same adjoint equations:
        dJ/dv_b = sum over grid points in block b of (dH/du) * (trapezoid weight).
    Returns the same keys as optimal_control, plus the projected-gradient size
    at the solution (the first-order optimality check)."""
    from scipy.optimize import minimize
    t = np.asarray(t, float)
    block = np.minimum(((t - t[0]) // block_days).astype(int), int((t[-1] - t[0]) // block_days))
    nb = block.max() + 1
    wt = np.zeros(len(t))
    dt = np.diff(t)
    wt[:-1] += dt / 2
    wt[1:] += dt / 2
    use1, use2 = u1_max > 0, u2_max > 0
    n1 = nb if use1 else 0

    def unpack(v):
        u1 = v[block] if use1 else np.zeros(len(t))
        u2 = v[n1 + block] if use2 else np.zeros(len(t))
        return u1, u2

    def fun(v):
        u1, u2 = unpack(v)
        x = rk4_forward(x0, t, u1, u2, p)
        lam = rk4_backward(x, t, u1, u2, p, w)
        a1, a2 = switching(x, lam, u1, u2, p, w)
        g = []
        if use1:
            g.append(np.bincount(block, (a1 + w["eta1"] * u1) * wt, minlength=nb))
        if use2:
            g.append(np.bincount(block, (a2 + w["eta2"] * u2) * wt, minlength=nb))
        return objective(x, t, u1, u2, p, w), np.concatenate(g)

    v0 = np.array(([u1_init] * nb if use1 else []) + ([u2_init] * nb if use2 else []), dtype=float)
    bounds = ([(0, u1_max)] * nb if use1 else []) + ([(0, u2_max)] * nb if use2 else [])
    res = minimize(fun, v0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=maxiter, ftol=1e-10, gtol=1e-7))
    u1, u2 = unpack(res.x)
    x = rk4_forward(x0, t, u1, u2, p)
    lam = rk4_backward(x, t, u1, u2, p, w)
    J, g = fun(res.x)
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    pg = np.where((res.x <= lo + 1e-12) & (g > 0), 0, np.where((res.x >= hi - 1e-12) & (g < 0), 0, g))
    return dict(u1=u1, u2=u2, x=x, lam=lam, J=J, iterations=res.nit,
                converged=bool(res.success), change=float(np.abs(pg).max()),
                message=str(res.message), history=[])


def best_direct_control(x0, t, p, w, u1_max, u2_max, **kw):
    """Direct method from no control, half and full controls; keep the lowest J."""
    runs = [optimal_control_direct(x0, t, p, w, u1_max, u2_max, u1_init=fr * u1_max,
                                   u2_init=fr * u2_max, **kw) for fr in (0.0, 0.5, 1.0)]
    best = min(runs, key=lambda r: r["J"])
    best["J_all_starts"] = [r["J"] for r in runs]
    return best


# ---------------------------------------------------------------- summaries
def outcomes(x, t, u1, u2, p):
    """Cases, doses and isolation person-days over the grid."""
    ix = p["ix"]
    U = unvaccinated_reached(x, p)
    return dict(
        cases=(x[-1, ix["C1"]] + x[-1, ix["C2"]]) - (x[0, ix["C1"]] + x[0, ix["C2"]]),
        doses=np.trapezoid(u1 * U, t),
        doses_effective=np.trapezoid(u1 * (x[:, ix["S2"]] + x[:, ix["E2"][0]]), t),
        isolation_days=np.trapezoid(u2 * infectious2(x, p), t),
    )
