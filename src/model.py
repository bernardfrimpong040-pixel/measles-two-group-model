"""
Two-group SV1V2EIR measles model with preferential mixing and staged
(Erlang-distributed) latent and infectious periods.

Groups:  k = 1  the general, well-vaccinated population
         k = 2  the under-vaccinated community (its transmission network)

Compartments in each group k:
  S_k            unvaccinated, susceptible
  V1_k           one MMR dose  (leaky protection, efficacy eps1)
  V2_k           two MMR doses (leaky protection, efficacy eps2)
  E_k,1..E_k,m   infected, not yet infectious (latent), m stages
  I_k,1..I_k,n   infectious, n stages; the first n/2 stages come before the
                 rash and the last n/2 after it, so isolating a case at rash
                 onset removes exactly half of its expected infectiousness
  R_k            recovered (immune)
plus C_k, the cumulative number of rash onsets (reported cases are counted at
the rash), used to compare the model with case counts.

Stages make the latent and infectious periods gamma (Erlang) distributed
instead of exponential.  With mean latent period D_E and mean infectious
period D_I, the mean generation interval is
    T_g = D_E + (D_I / 2) (1 + 1/n),
because infectiousness is constant while infectious.  With D_E = 7, D_I = 8
and n = 4, T_g = 12.0 days, close to the measured serial interval of measles
(11.7 days, Vink et al. 2014).  With exponential periods (m = n = 1) it would
be D_E + D_I = 15-18 days, too long.

Force of infection on group k:
  lambda_k = beta * [ theta * I_k / N_k  +  (1 - theta) * (I_1 + I_2) / N ]
with I_k the sum over infectious stages and N = N_1 + N_2.
theta = 1 : each group only meets its own members
theta = 0 : everyone mixes at random (proportionate mixing)
R0 = beta * D_I  (expected infectious time is D_I whatever the number of stages).

Time unit: days.
"""

import numpy as np
from scipy.integrate import solve_ivp

M_LATENT, N_INFECTIOUS = 4, 4          # number of stages (n must be even)
D_LATENT, D_INFECTIOUS = 7.0, 8.0      # mean durations in days (main analysis)


# ------------------------------------------------- state layout
def layout(m=M_LATENT, n=N_INFECTIOUS):
    """Index of every compartment in the state vector.

    Returns a dict with integer indices for S, V1, V2, R, C and index arrays
    for E (m stages) and I (n stages), for each group k = 1, 2 (keys 'S1', ...)."""
    idx, pos = {}, 0
    for k in (1, 2):
        for name in ("S", "V1", "V2"):
            idx[f"{name}{k}"] = pos
            pos += 1
        idx[f"E{k}"] = np.arange(pos, pos + m)
        pos += m
        idx[f"I{k}"] = np.arange(pos, pos + n)
        pos += n
        for name in ("R", "C"):
            idx[f"{name}{k}"] = pos
            pos += 1
    idx["size"] = pos
    idx["m"], idx["n"] = m, n
    return idx


def state_names(m=M_LATENT, n=N_INFECTIOUS):
    names = []
    for k in (1, 2):
        names += [f"S{k}", f"V1{k}", f"V2{k}"]
        names += [f"E{k}_{j + 1}" for j in range(m)]
        names += [f"I{k}_{j + 1}" for j in range(n)]
        names += [f"R{k}", f"C{k}"]
    return names


STATE_NAMES = state_names()


def force_of_infection(I1, I2, N1, N2, beta, theta):
    N = N1 + N2
    lam1 = beta * (theta * I1 / N1 + (1 - theta) * (I1 + I2) / N)
    lam2 = beta * (theta * I2 / N2 + (1 - theta) * (I1 + I2) / N)
    return lam1, lam2


def rhs(t, y, p, u=(0.0, 0.0)):
    """Right-hand side of the ODE system.

    p : dict with beta, theta, eps1, eps2, N1, N2 and optionally
        D_E, D_I (mean latent / infectious periods), m, n (stages),
        kappa2 (heterogeneous susceptibility in group 2, see below),
        S2_0 (initial unvaccinated susceptibles in group 2, needed with kappa2).
    u : (u1, u2) catch-up vaccination rates (per day) moving S -> V1.

    kappa2 > 0 makes susceptibility in group 2 gamma-distributed with squared
    coefficient of variation kappa2: the most susceptible are infected first,
    so the force of infection on the remaining unvaccinated susceptibles falls
    as (S2 / S2_0)^kappa2 (Novozhilov 2008).  kappa2 = 0 is the usual model.
    """
    m, n = p.get("m", M_LATENT), p.get("n", N_INFECTIOUS)
    ix = layout(m, n)
    rE, rI = m / p.get("D_E", D_LATENT), n / p.get("D_I", D_INFECTIOUS)
    e1, e2 = p["eps1"], p["eps2"]
    I1, I2 = y[ix["I1"]].sum(axis=0), y[ix["I2"]].sum(axis=0)
    lam1, lam2 = force_of_infection(I1, I2, p["N1"], p["N2"], p["beta"], p["theta"])

    dy = np.zeros_like(y)
    kappa = p.get("kappa2", 0.0)
    for k, lam, uk in ((1, lam1, u[0]), (2, lam2, u[1])):
        S, V1, V2 = y[ix[f"S{k}"]], y[ix[f"V1{k}"]], y[ix[f"V2{k}"]]
        E, I = y[ix[f"E{k}"]], y[ix[f"I{k}"]]
        lamS = lam
        if k == 2 and kappa > 0:
            lamS = lam * np.maximum(S / p["S2_0"], 0.0) ** kappa
        new_inf = lamS * S + lam * ((1 - e1) * V1 + (1 - e2) * V2)
        dy[ix[f"S{k}"]] = -lamS * S - uk * S
        dy[ix[f"V1{k}"]] = uk * S - (1 - e1) * lam * V1
        dy[ix[f"V2{k}"]] = -(1 - e2) * lam * V2
        flowE = rE * E
        dE = -flowE
        dE[0] += new_inf
        dE[1:] += flowE[:-1]
        flowI = rI * I
        dI = -flowI
        dI[0] += flowE[-1]
        dI[1:] += flowI[:-1]
        dy[ix[f"E{k}"]] = dE
        dy[ix[f"I{k}"]] = dI
        dy[ix[f"R{k}"]] = flowI[-1]
        dy[ix[f"C{k}"]] = flowI[n // 2 - 1]        # rash onset = leaving the last pre-rash stage
    return dy


# ------------------------------------------------- generation interval
def generation_interval(D_E=D_LATENT, D_I=D_INFECTIOUS, n=N_INFECTIOUS):
    """Mean generation interval T_g = D_E + (D_I/2)(1 + 1/n)."""
    return D_E + 0.5 * D_I * (1 + 1 / n)


def R_from_growth(r, D_E=D_LATENT, D_I=D_INFECTIOUS, m=M_LATENT, n=N_INFECTIOUS):
    """Euler-Lotka: reproduction number implied by exponential growth rate r
    (per day) for Erlang(m) latent and Erlang(n) infectious periods with
    constant infectiousness:
        1/R = (1 + r D_E/m)^(-m) * [1 - (1 + r D_I/n)^(-n)] / (r D_I).
    """
    r = np.asarray(r, dtype=float)
    small = np.abs(r) < 1e-10
    rr = np.where(small, 1e-10, r)
    latent = (1 + rr * D_E / m) ** m
    infectious = rr * D_I / (1 - (1 + rr * D_I / n) ** (-n))
    return np.where(small, 1.0, latent * infectious)


# ------------------------------------------------- reproduction number
def effective_susceptibility(c1, c2, eps1, eps2):
    """Fraction of a group that is (effectively) susceptible.

    c1 = fraction with exactly one dose, c2 = fraction with two doses.
    s = (1 - c1 - c2) + (1 - eps1) c1 + (1 - eps2) c2 = 1 - eps1 c1 - eps2 c2
    """
    return 1.0 - eps1 * c1 - eps2 * c2


def next_generation_matrix(R0, theta, p1, s1, s2):
    """K[k, j] = expected new infections in group k caused by ONE
    infectious person in group j, at the start of the outbreak.

    K = R0 * diag(s) * (theta * I + (1 - theta) * p 1^T),   R0 = beta * D_I
    """
    p = np.array([p1, 1 - p1])
    s = np.array([s1, s2])
    M = theta * np.eye(2) + (1 - theta) * np.outer(p, np.ones(2))
    return R0 * np.diag(s) @ M


def reproduction_number(R0, theta, p1, s1, s2):
    """Largest eigenvalue of K, written out in closed form for a 2x2 matrix."""
    K = next_generation_matrix(R0, theta, p1, s1, s2)
    a, b, c, d = K[0, 0], K[0, 1], K[1, 0], K[1, 1]
    return 0.5 * ((a + d) + np.sqrt((a - d) ** 2 + 4 * b * c))


def critical_reduction(R0, theta, p1, s1, s2):
    """Share x of the community's transmission that must be removed for R_v < 1,
    whether by immunising community susceptibles (scaling row 2 of K) or by
    isolation and quarantine (scaling column 2 of K).  Exact:
        x* = 1 - (1 - K11) / [(1 - K11) K22 + K12 K21],   valid when K11 < 1.
    Returns 0 if R_v <= 1 already and nan if group 1 alone is above threshold."""
    K = next_generation_matrix(R0, theta, p1, s1, s2)
    a, b, c, d = K[0, 0], K[0, 1], K[1, 0], K[1, 1]
    if a >= 1:
        return np.nan
    x = 1 - (1 - a) / ((1 - a) * d + b * c)
    return max(0.0, x)


def critical_s2(R0, theta, p1, s1):
    """Largest susceptible fraction in group 2 that still gives R_v < 1
    (given group 1's susceptible fraction s1).  Returns 0 if group 1 alone
    is already above threshold (no value of s2 can save it)."""
    p2 = 1 - p1
    a11 = R0 * s1 * (theta + (1 - theta) * p1)
    if a11 >= 1:
        return 0.0
    denom = R0 * (theta + (1 - theta) * p2) * (1 - a11) \
        + R0 ** 2 * s1 * (1 - theta) ** 2 * p1 * p2
    return min(1.0, (1 - a11) / denom)


def critical_coverage_group2(R0, theta, p1, s1, eps2):
    """Two-dose MMR coverage needed in group 2 for R_v < 1."""
    return (1 - critical_s2(R0, theta, p1, s1)) / eps2


# ------------------------------------------------- simulation helpers
def growth_seed(p, s2, total, m=M_LATENT, n=N_INFECTIOUS):
    """Split 'total' initially infected community members over the latent and
    infectious stages in proportion to the dominant eigenvector of the
    linearised community-only infected subsystem (so the model starts on its
    exponential-growth path instead of with an artificial transient).
    Returns (E stages, I stages)."""
    rE, rI = m / p.get("D_E", D_LATENT), n / p.get("D_I", D_INFECTIOUS)
    N = p["N1"] + p["N2"]
    trans = p["beta"] * s2 * (p["theta"] + (1 - p["theta"]) * p["N2"] / N)
    A = np.zeros((m + n, m + n))
    for j in range(m):
        A[j, j] = -rE
        if j > 0:
            A[j, j - 1] = rE
    for j in range(n):
        A[m + j, m + j] = -rI
        A[m + j, m + j - 1] = rE if j == 0 else rI
    A[0, m:] += trans
    w, v = np.linalg.eig(A)
    vec = np.abs(np.real(v[:, np.argmax(np.real(w))]))
    vec = vec / vec.sum() * total
    return vec[:m], vec[m:]


def initial_state(N1, N2, cov1, cov2, E0=(0.0, 0.0), I0=(0.0, 1.0),
                  m=M_LATENT, n=N_INFECTIOUS):
    """cov_k = (one-dose fraction, two-dose fraction) in group k.
    E0, I0 = numbers latent / infectious in each group, placed in the first
    latent stage and the first infectious stage."""
    ix = layout(m, n)
    y = np.zeros(ix["size"])
    for k, N, (c1, c2), e0, i0 in ((1, N1, cov1, E0[0], I0[0]), (2, N2, cov2, E0[1], I0[1])):
        y[ix[f"V1{k}"]] = c1 * N
        y[ix[f"V2{k}"]] = c2 * N
        y[ix[f"S{k}"]] = N - c1 * N - c2 * N - e0 - i0
        y[ix[f"E{k}"][0]] = e0
        y[ix[f"I{k}"][0]] = i0
    return y


def simulate(p, y0, t_end, u=(0.0, 0.0), t_eval=None):
    return solve_ivp(rhs, (0, t_end), y0, args=(p, u), method="LSODA",
                     t_eval=t_eval, rtol=1e-8, atol=1e-8)
