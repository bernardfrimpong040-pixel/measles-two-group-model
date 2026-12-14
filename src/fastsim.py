"""
Fast fixed-step solver for the staged two-group model (used by the fits).

The fits run the model tens of thousands of times, so the right-hand side of
model.rhs is written out again here and compiled with numba, and the
equations are integrated with the classical 4th-order Runge-Kutta method on a
fixed step (default 0.25 day).  src/02_check_reproduction_number.py checks
that this solver and scipy's adaptive LSODA (model.simulate) give the same
case counts.

State layout per group (offset g = 0 for group 1, 5 + m + n for group 2):
  g: S, g+1: V1, g+2: V2, g+3 .. g+2+m: E stages, g+3+m .. g+2+m+n: I stages,
  g+3+m+n: R, g+4+m+n: C (cumulative rash onsets)
"""

import numpy as np
from numba import njit


@njit(cache=True)
def _rhs(t, y, out, beta, theta, eps1, eps2, N1, N2, rE, rI, m, n,
         kappa, S2_0, mfac, tc, w):
    gsize = 5 + m + n
    g2 = gsize
    # transmission change (H2/H3): smooth logistic step from 1 to mfac
    b = beta
    if mfac != 1.0:
        z = (t - tc) / (w / 4.0)
        b = beta * (1.0 + (mfac - 1.0) / (1.0 + np.exp(-z)))
    I1 = 0.0
    I2 = 0.0
    for j in range(n):
        I1 += y[3 + m + j]
        I2 += y[g2 + 3 + m + j]
    N = N1 + N2
    lam1 = b * (theta * I1 / N1 + (1.0 - theta) * (I1 + I2) / N)
    lam2 = b * (theta * I2 / N2 + (1.0 - theta) * (I1 + I2) / N)
    for k in range(2):
        g = 0 if k == 0 else g2
        lam = lam1 if k == 0 else lam2
        S = y[g]
        V1 = y[g + 1]
        V2 = y[g + 2]
        lamS = lam
        if k == 1 and kappa > 0.0:
            ratio = S / S2_0
            if ratio < 0.0:
                ratio = 0.0
            lamS = lam * ratio ** kappa
        new_inf = lamS * S + lam * ((1.0 - eps1) * V1 + (1.0 - eps2) * V2)
        out[g] = -lamS * S
        out[g + 1] = -(1.0 - eps1) * lam * V1
        out[g + 2] = -(1.0 - eps2) * lam * V2
        prev = new_inf
        for j in range(m):
            f = rE * y[g + 3 + j]
            out[g + 3 + j] = prev - f
            prev = f
        for j in range(n):
            f = rI * y[g + 3 + m + j]
            out[g + 3 + m + j] = prev - f
            if j == n // 2 - 1:
                out[g + 4 + m + n] = f          # rash onsets
            prev = f
        out[g + 3 + m + n] = prev               # recoveries


@njit(cache=True)
def rk4_edges(y0, beta, theta, eps1, eps2, N1, N2, rE, rI, m, n,
              kappa, S2_0, mfac, tc, w, dt, steps_per_period, n_periods):
    """Integrate and return the state at every period edge (n_periods + 1 rows)."""
    d = y0.shape[0]
    out = np.empty((n_periods + 1, d))
    y = y0.copy()
    out[0] = y
    k1 = np.empty(d)
    k2 = np.empty(d)
    k3 = np.empty(d)
    k4 = np.empty(d)
    tmp = np.empty(d)
    t = 0.0
    for p in range(n_periods):
        for s in range(steps_per_period):
            _rhs(t, y, k1, beta, theta, eps1, eps2, N1, N2, rE, rI, m, n, kappa, S2_0, mfac, tc, w)
            for i in range(d):
                tmp[i] = y[i] + 0.5 * dt * k1[i]
            _rhs(t + 0.5 * dt, tmp, k2, beta, theta, eps1, eps2, N1, N2, rE, rI, m, n, kappa, S2_0, mfac, tc, w)
            for i in range(d):
                tmp[i] = y[i] + 0.5 * dt * k2[i]
            _rhs(t + 0.5 * dt, tmp, k3, beta, theta, eps1, eps2, N1, N2, rE, rI, m, n, kappa, S2_0, mfac, tc, w)
            for i in range(d):
                tmp[i] = y[i] + dt * k3[i]
            _rhs(t + dt, tmp, k4, beta, theta, eps1, eps2, N1, N2, rE, rI, m, n, kappa, S2_0, mfac, tc, w)
            for i in range(d):
                y[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            t += dt
        out[p + 1] = y
    return out


@njit(cache=True)
def tau_leap_total(y0, beta, theta, eps1, eps2, N1, N2, rE, rI, m, n, dt, t_end, seed):
    """One stochastic run of the same model (binomial tau-leaping, step dt):
    each step, every person leaves a compartment with probability
    1 - exp(-rate * dt).  Returns the total number of rash onsets."""
    np.random.seed(seed)
    y = np.empty(y0.shape[0], dtype=np.int64)
    for i in range(y0.shape[0]):
        y[i] = int(np.floor(y0[i] + np.random.random()))   # unbiased rounding of the start
    g2 = 5 + m + n
    t = 0.0
    pE = 1.0 - np.exp(-rE * dt)
    pI = 1.0 - np.exp(-rI * dt)
    while t < t_end:
        I1 = 0
        I2 = 0
        E_any = 0
        for j in range(n):
            I1 += y[3 + m + j]
            I2 += y[g2 + 3 + m + j]
        for j in range(m):
            E_any += y[3 + j] + y[g2 + 3 + j]
        if I1 + I2 + E_any == 0:
            break
        N = N1 + N2
        lam1 = beta * (theta * I1 / N1 + (1.0 - theta) * (I1 + I2) / N)
        lam2 = beta * (theta * I2 / N2 + (1.0 - theta) * (I1 + I2) / N)
        for k in range(2):
            g = 0 if k == 0 else g2
            lam = lam1 if k == 0 else lam2
            inf_S = np.random.binomial(y[g], 1.0 - np.exp(-lam * dt))
            inf_V1 = np.random.binomial(y[g + 1], 1.0 - np.exp(-(1.0 - eps1) * lam * dt))
            inf_V2 = np.random.binomial(y[g + 2], 1.0 - np.exp(-(1.0 - eps2) * lam * dt))
            y[g] -= inf_S
            y[g + 1] -= inf_V1
            y[g + 2] -= inf_V2
            inflow = inf_S + inf_V1 + inf_V2
            for j in range(m):
                out = np.random.binomial(y[g + 3 + j], pE)
                y[g + 3 + j] += inflow - out
                inflow = out
            for j in range(n):
                out = np.random.binomial(y[g + 3 + m + j], pI)
                y[g + 3 + m + j] += inflow - out
                if j == n // 2 - 1:
                    y[g + 4 + m + n] += out
                inflow = out
            y[g + 3 + m + n] += inflow
        t += dt
    return y[4 + m + n] + y[g2 + 4 + m + n]


def simulate_edges(p, y0, n_periods, period_days, dt=0.25, kappa=0.0, S2_0=1.0,
                   mfac=1.0, tc=0.0, w=7.0):
    """Python wrapper: state at the period edges for model-parameter dict p."""
    steps = int(round(period_days / dt))
    return rk4_edges(np.asarray(y0, dtype=np.float64), float(p["beta"]), float(p["theta"]),
                     float(p["eps1"]), float(p["eps2"]), float(p["N1"]), float(p["N2"]),
                     float(p["m"] / p["D_E"]), float(p["n"] / p["D_I"]), int(p["m"]), int(p["n"]),
                     float(kappa), float(S2_0), float(mfac), float(tc), float(w),
                     float(period_days / steps), steps, int(n_periods))
