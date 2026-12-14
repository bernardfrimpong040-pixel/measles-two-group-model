"""
Compiled (numba) version of the control model in control.py.

control.py states the control problem in plain numpy and is the reference.
The forward-backward sweep integrates the states and the adjoints thousands
of times, which is slow in plain Python, so the same equations are written out
again here and compiled.  The Jacobian is written out analytically (control.py
uses the complex-step method); src/08_check_control.py checks that the two
versions agree.

State layout as model.layout(m, n): per group  S, V1, V2, E_1..E_m, I_1..I_n,
R, C; group 2 starts at offset 5 + m + n.
prm = [beta, theta, eps1, eps2, eps_pep, N1, N2, rE, rI, iso_from]
iso_from: first infectious stage (0-based) that isolation acts on; 0 = all stages
(the main analysis), n/2 = only the stages after the rash (isolation at rash
onset).  The analytic Jacobian assumes iso_from = 0, so iso_from > 0 is used only
for constant responses (forward runs), never in the optimisation.
w   = [c_d, c_q, eta1, eta2]
"""

import numpy as np
from numba import njit


@njit(cache=True)
def f(x, u1, u2, prm, m, n, out):
    beta, theta, eps1, eps2, eps_pep, N1, N2, rE, rI = prm[:9]
    iso_from = int(prm[9])
    N = N1 + N2
    g2 = 5 + m + n
    I1 = 0.0
    I2e = 0.0
    for j in range(n):
        I1 += x[3 + m + j]
        I2e += (1.0 - u2) * x[g2 + 3 + m + j] if j >= iso_from else x[g2 + 3 + m + j]
    lam1 = beta * (theta * I1 / N1 + (1.0 - theta) * (I1 + I2e) / N)
    lam2 = beta * (theta * I2e / N2 + (1.0 - theta) * (I1 + I2e) / N)
    for k in range(2):
        g = 0 if k == 0 else g2
        lam = lam1 if k == 0 else lam2
        uk = 0.0 if k == 0 else u1
        S, V1, V2 = x[g], x[g + 1], x[g + 2]
        out[g] = -lam * S - uk * S
        out[g + 1] = uk * S - (1.0 - eps1) * lam * V1
        out[g + 2] = -(1.0 - eps2) * lam * V2
        new_inf = lam * (S + (1.0 - eps1) * V1 + (1.0 - eps2) * V2)
        pep = uk * eps_pep * x[g + 3]
        prev = new_inf
        for j in range(m):
            fl = rE * x[g + 3 + j]
            out[g + 3 + j] = prev - fl
            prev = fl
        out[g + 3] -= pep
        for j in range(n):
            fl = rI * x[g + 3 + m + j]
            out[g + 3 + m + j] = prev - fl
            prev = fl
        out[g + 3 + m + n] = prev + pep
        out[g + 4 + m + n] = rI * x[g + 3 + m + n // 2 - 1]


@njit(cache=True)
def jac(x, u1, u2, prm, m, n, J):
    """Analytic Jacobian d f / d x (isolation of every infectious stage, iso_from = 0)."""
    beta, theta, eps1, eps2, eps_pep, N1, N2, rE, rI = prm[:9]
    N = N1 + N2
    g2 = 5 + m + n
    J[:, :] = 0.0
    I1 = 0.0
    I2 = 0.0
    for j in range(n):
        I1 += x[3 + m + j]
        I2 += x[g2 + 3 + m + j]
    I2e = (1.0 - u2) * I2
    lam1 = beta * (theta * I1 / N1 + (1.0 - theta) * (I1 + I2e) / N)
    lam2 = beta * (theta * I2e / N2 + (1.0 - theta) * (I1 + I2e) / N)
    # d lam_k / d (each I stage of group 1, of group 2)
    d11 = beta * (theta / N1 + (1.0 - theta) / N)
    d12 = beta * (1.0 - theta) * (1.0 - u2) / N
    d21 = beta * (1.0 - theta) / N
    d22 = beta * (theta / N2 + (1.0 - theta) / N) * (1.0 - u2)
    for k in range(2):
        g = 0 if k == 0 else g2
        lam = lam1 if k == 0 else lam2
        da = d11 if k == 0 else d21      # w.r.t. group-1 I stages
        db = d12 if k == 0 else d22      # w.r.t. group-2 I stages
        uk = 0.0 if k == 0 else u1
        S, V1, V2 = x[g], x[g + 1], x[g + 2]
        Seff = S + (1.0 - eps1) * V1 + (1.0 - eps2) * V2
        e0 = g + 3
        J[g, g] = -lam - uk
        J[g + 1, g] = uk
        J[g + 1, g + 1] = -(1.0 - eps1) * lam
        J[g + 2, g + 2] = -(1.0 - eps2) * lam
        J[e0, g] = lam
        J[e0, g + 1] = (1.0 - eps1) * lam
        J[e0, g + 2] = (1.0 - eps2) * lam
        for j in range(n):
            for gg, d in ((0, da), (g2, db)):
                col = gg + 3 + m + j
                J[g, col] += -S * d
                J[g + 1, col] += -(1.0 - eps1) * V1 * d
                J[g + 2, col] += -(1.0 - eps2) * V2 * d
                J[e0, col] += Seff * d
        for j in range(m):
            J[g + 3 + j, g + 3 + j] += -rE
            if j > 0:
                J[g + 3 + j, g + 2 + j] += rE
        J[e0, e0] += -uk * eps_pep
        i0 = g + 3 + m
        J[i0, g + 2 + m] += rE
        for j in range(n):
            J[i0 + j, i0 + j] += -rI
            if j > 0:
                J[i0 + j, i0 + j - 1] += rI
        J[g + 3 + m + n, i0 + n - 1] += rI
        J[g + 3 + m + n, e0] += uk * eps_pep
        J[g + 4 + m + n, i0 + n // 2 - 1] += rI


@njit(cache=True)
def forward(x0, t, u1, u2, prm, m, n):
    d = len(x0)
    x = np.empty((len(t), d))
    x[0] = x0
    k1 = np.empty(d); k2 = np.empty(d); k3 = np.empty(d); k4 = np.empty(d)
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        m1 = 0.5 * (u1[i] + u1[i + 1])
        m2 = 0.5 * (u2[i] + u2[i + 1])
        f(x[i], u1[i], u2[i], prm, m, n, k1)
        f(x[i] + dt / 2 * k1, m1, m2, prm, m, n, k2)
        f(x[i] + dt / 2 * k2, m1, m2, prm, m, n, k3)
        f(x[i] + dt * k3, u1[i + 1], u2[i + 1], prm, m, n, k4)
        x[i + 1] = x[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


@njit(cache=True)
def _adj(lam, x, u1, u2, prm, w, m, n, J):
    g2 = 5 + m + n
    jac(x, u1, u2, prm, m, n, J)
    dL = np.zeros(len(x))
    rI = prm[8]
    dL[3 + m + n // 2 - 1] += rI
    dL[g2 + 3 + m + n // 2 - 1] += rI
    dose = w[0] * u1
    dL[g2] += dose
    for j in range(m):
        dL[g2 + 3 + j] += dose
    dL[g2 + 3 + m + n] += dose
    for j in range(n):
        dL[g2 + 3 + m + j] += w[1] * u2
    return -dL - J.T @ lam


@njit(cache=True)
def backward(x, t, u1, u2, prm, w, m, n):
    d = x.shape[1]
    lam = np.zeros_like(x)
    J = np.empty((d, d))
    for i in range(len(t) - 1, 0, -1):
        dt = t[i] - t[i - 1]
        xm = 0.5 * (x[i] + x[i - 1])
        m1 = 0.5 * (u1[i] + u1[i - 1])
        m2 = 0.5 * (u2[i] + u2[i - 1])
        k1 = _adj(lam[i], x[i], u1[i], u2[i], prm, w, m, n, J)
        k2 = _adj(lam[i] - dt / 2 * k1, xm, m1, m2, prm, w, m, n, J)
        k3 = _adj(lam[i] - dt / 2 * k2, xm, m1, m2, prm, w, m, n, J)
        k4 = _adj(lam[i] - dt * k3, x[i - 1], u1[i - 1], u2[i - 1], prm, w, m, n, J)
        lam[i - 1] = lam[i] - dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return lam


@njit(cache=True)
def switching(x, lam, u1, u2, prm, w, m, n):
    """a1, a2 with dH/du1 = a1 + eta1 u1 and dH/du2 = a2 + eta2 u2."""
    g2 = 5 + m + n
    T, d = x.shape
    a1 = np.empty(T)
    a2 = np.empty(T)
    fa = np.empty(d); fb = np.empty(d)
    for i in range(T):
        U = x[i, g2]
        for j in range(m):
            U += x[i, g2 + 3 + j]
        U += x[i, g2 + 3 + m + n]
        I2 = 0.0
        for j in range(n):
            I2 += x[i, g2 + 3 + m + j]
        f(x[i], 1.0, u2[i], prm, m, n, fa)
        f(x[i], 0.0, u2[i], prm, m, n, fb)
        a1[i] = w[0] * U + lam[i] @ (fa - fb)
        f(x[i], u1[i], 1.0, prm, m, n, fa)
        f(x[i], u1[i], 0.0, prm, m, n, fb)
        a2[i] = w[1] * I2 + lam[i] @ (fa - fb)
    return a1, a2


def pack(p, w=None):
    """Parameter arrays for the compiled functions from a control.prepare dict."""
    prm = np.array([p["beta"], p["theta"], 0.93, 0.97, p["eps_pep"], p["N1"], p["N2"],
                    p["rE"], p["rI"], p.get("iso_from", 0)], dtype=float)
    if w is not None:
        assert p.get("iso_from", 0) == 0, "the adjoint assumes isolation of every stage"
    if w is None:
        return prm
    return prm, np.array([w["c_d"], w["c_q"], w["eta1"], w["eta2"]], dtype=float)
