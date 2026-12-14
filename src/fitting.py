"""
Tools for fitting the two-group model to an outbreak's case counts.

The idea in plain words
-----------------------
1. Pick values for the unknown parameters.
2. Run the ODE model and read off how many rash onsets occurred in each
   2-week period (the model's "expected cases").
3. Score how well the expected cases match the reported cases using the
   negative-binomial likelihood (a count distribution that allows extra
   noise, e.g. reporting backlogs).
4. Let an optimiser change the parameters to get the best score, starting
   from several guesses so it does not get stuck in a poor solution.

Populations (version 4)
-----------------------
  group 1  the general population of the outbreak area, size N_general (fixed)
  group 2  the part of the community that the outbreak reached (its
           transmission network), size N2eff
Community members outside the network are assumed to have had no contact with
the outbreak.  They are left out of the model altogether (they are NOT added
to the general population, as in version 3, where they were implicitly given
the general population's immunity).

Unknown parameters
------------------
  R0     basic reproduction number                      [8, 25]
  theta  share of contacts kept inside the community    (0, 1)
  s1     susceptible fraction of the general population [0, 0.08]
  N2eff  size of the community's transmission network
  I0     number infected (latent + infectious) at the start of the series
  k      negative-binomial dispersion (small k = noisy reporting)
  m, tc, w   change in transmission (hypotheses H2 and H3): transmission is
         multiplied by a factor that moves smoothly from 1 to m around day tc,
         over about w days
  kappa  heterogeneity of susceptibility in the community (hypothesis H4)

Any of these can be held FIXED by passing it in the dictionary `fixed`,
e.g. fixed={"R0": 15}.  That is how the profile likelihoods are built.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.special import gammaln, expit, logit

from model import (rhs, layout, growth_seed, reproduction_number, critical_s2,
                   critical_reduction, D_LATENT, D_INFECTIOUS, M_LATENT, N_INFECTIOUS)
from fastsim import simulate_edges

DAYS_PER_PERIOD = 14          # we fit 2-week totals (a setting may override this)
EPS1, EPS2 = 0.93, 0.97       # vaccine efficacy (CDC)
K_POISSON = 1e4               # above this dispersion the negative binomial is a Poisson

# Each parameter: (lower bound, upper bound, type of transformation)
#   "logistic": any real number x -> lower + (upper - lower) * expit(x)
#   "log"     : any real number x -> exp(x)   (only needs to be positive)
BOUNDS = {
    "R0":    (8.0, 25.0, "logistic"),
    "theta": (0.0, 1.0, "logistic"),
    "s1":    (0.0, 0.08, "logistic"),   # 0.08 = 1 - 0.92 (NHANES serology)
    "N2eff": None,                       # set per outbreak (see setting)
    "I0":    (None, None, "log"),
    "k":     (None, None, "log"),
    "m":     (0.02, 5.0, "logistic"),    # m < 1: transmission falls; m > 1: rises
    "tc":    None,                       # set per outbreak (see setting)
    "w":     (2.0, 60.0, "logistic"),    # width (days) of the change in transmission
    "kappa": (0.0, 100.0, "logistic"),   # squared CV of susceptibility (H4)
}
ORDER = ["R0", "theta", "s1", "N2eff", "I0", "k", "m", "tc", "w", "kappa"]
NEUTRAL = {"m": 1.0, "tc": 0.0, "w": 7.0, "kappa": 0.0}   # values that switch a feature off


# ---------------------------------------------------------------- data
def biweekly(weekly_cases):
    """Add weeks in pairs: [w0+w1, w2+w3, ...]. A last odd week is dropped."""
    weekly_cases = np.asarray(weekly_cases, dtype=float)
    n = len(weekly_cases) // 2 * 2
    return weekly_cases[:n].reshape(-1, 2).sum(axis=1)


# ---------------------------------------------------------------- parameters
def _bounds(name, setting):
    if name == "N2eff":
        lo, hi = setting["N2eff_bounds"]
        return lo, hi, "logistic"
    if name == "tc":
        lo, hi = setting["tc_bounds"]
        return lo, hi, "logistic"
    return BOUNDS[name]


def to_real(name, value, setting):
    """parameter value -> unbounded number the optimiser works with"""
    lo, hi, kind = _bounds(name, setting)
    if kind == "log":
        return np.log(value)
    frac = np.clip((value - lo) / (hi - lo), 1e-9, 1 - 1e-9)
    return logit(frac)


def from_real(name, x, setting):
    """unbounded number -> parameter value inside its bounds"""
    lo, hi, kind = _bounds(name, setting)
    if kind == "log":
        return np.exp(x)
    return lo + (hi - lo) * expit(x)


def free_names(fixed):
    return [n for n in ORDER if n not in fixed]


def unpack(x, setting, fixed):
    par = dict(fixed)
    for name, xi in zip(free_names(fixed), x):
        par[name] = from_real(name, xi, setting)
    return par


def pack(par, setting, fixed):
    return np.array([to_real(n, par[n], setting) for n in free_names(fixed)])


def at_bound(par, setting, fixed, tol=1e-3):
    """Names of free parameters that ended within tol (relative) of a bound."""
    out = []
    for name in free_names(fixed):
        lo, hi, kind = _bounds(name, setting)
        if kind != "logistic":
            continue
        frac = (par[name] - lo) / (hi - lo)
        if frac < tol or frac > 1 - tol:
            out.append(name)
    return out


# ---------------------------------------------------------------- model run
def model_parameters(par, setting):
    """ODE parameter dictionary for a parameter set."""
    N2 = par["N2eff"]
    N1 = setting["N_general"]
    gamma_bar = 1 / setting.get("D_I", D_INFECTIOUS)
    p = dict(beta=par["R0"] * gamma_bar, theta=par["theta"],
             eps1=EPS1, eps2=setting.get("eps2", EPS2), N1=N1, N2=N2,
             D_E=setting.get("D_E", D_LATENT), D_I=setting.get("D_I", D_INFECTIOUS),
             m=setting.get("m_stages", M_LATENT), n=setting.get("n_stages", N_INFECTIOUS))
    return p


def initial_vector(par, setting, p):
    """General population: s1*N1 susceptible, the rest immune (put in R).
    Community network: c22 with two doses, the rest unvaccinated; the seed I0
    is spread over the latent and infectious stages along the growth path."""
    ix = layout(p["m"], p["n"])
    c22 = setting["c22"]
    N1, N2 = p["N1"], p["N2"]
    s2 = 1 - p["eps2"] * c22
    y0 = np.zeros(ix["size"])
    y0[ix["S1"]] = par["s1"] * N1
    y0[ix["R1"]] = (1 - par["s1"]) * N1
    E0, I0s = growth_seed(p, s2, par["I0"], p["m"], p["n"])
    y0[ix["S2"]] = (1 - c22) * N2 - par["I0"]
    y0[ix["V22"]] = c22 * N2
    y0[ix["E2"]] = E0
    y0[ix["I2"]] = I0s
    return y0


def run_model(par, setting, n_periods, return_solution=False, solver="rk4"):
    """Run the ODE model; return expected rash onsets per period, split into
    (general population, community network).

    setting holds the fixed, sourced numbers for one outbreak:
      N_general  general population of the outbreak area
      c22        two-dose MMR coverage in the community
    solver "rk4" uses the compiled fixed-step solver (fastsim.py); "lsoda"
    uses scipy's adaptive solver on model.rhs (the reference, for checks).
    """
    p = model_parameters(par, setting)
    ix = layout(p["m"], p["n"])
    period = setting.get("period_days", DAYS_PER_PERIOD)
    y0 = initial_vector(par, setting, p)
    kappa = par.get("kappa", 0.0)
    m, tc, w = par.get("m", 1.0), par.get("tc", 0.0), par.get("w", 7.0)

    if solver == "rk4" and not return_solution:
        Y = simulate_edges(p, y0, n_periods, period, kappa=kappa,
                           S2_0=max(y0[ix["S2"]], 1e-12), mfac=m, tc=tc, w=w)
        return np.diff(Y[:, ix["C1"]]), np.diff(Y[:, ix["C2"]])

    if kappa > 0:
        p["kappa2"], p["S2_0"] = kappa, y0[ix["S2"]]
    # H2/H3: transmission multiplied by a factor moving smoothly from 1 to m
    # around day tc, over about w days.
    if m == 1.0:
        ode = rhs
    else:
        def ode(t, y, p, u):
            factor = 1 + (m - 1) * expit((t - tc) / (w / 4))   # 10-90% change over ~w days
            return rhs(t, y, dict(p, beta=p["beta"] * factor), u)

    t_edges = np.arange(n_periods + 1) * period
    sol = solve_ivp(ode, (0, t_edges[-1]), y0, args=(p, (0.0, 0.0)),
                    method="LSODA", t_eval=t_edges, rtol=1e-7, atol=1e-7)
    C1, C2 = sol.y[ix["C1"]], sol.y[ix["C2"]]
    if return_solution:
        return np.diff(C1), np.diff(C2), sol, p, ix
    return np.diff(C1), np.diff(C2)


# ---------------------------------------------------------------- likelihood
def negbin_loglik(observed, expected, k):
    """Negative-binomial log-likelihood, mean 'expected', dispersion k.
    Variance = mean + mean^2 / k.  For k above K_POISSON the Poisson
    log-likelihood is used (the limit as k -> infinity), because the gammaln
    terms lose precision there."""
    mu = np.maximum(expected, 1e-8)
    y = np.asarray(observed, dtype=float)
    if k > K_POISSON:
        return np.sum(y * np.log(mu) - mu - gammaln(y + 1))
    return np.sum(gammaln(y + k) - gammaln(k) - gammaln(y + 1)
                  + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))


def neg_loglik(x, cases, setting, fixed):
    par = unpack(x, setting, fixed)
    if par["I0"] >= (1 - setting["c22"]) * par["N2eff"]:
        return 1e10                                   # seed larger than the network
    if par["k"] > 1e8:
        return 1e10
    try:
        e1, e2 = run_model(par, setting, len(cases))
    except Exception:
        return 1e10
    if len(e1) != len(cases) or not np.all(np.isfinite(e1 + e2)):
        return 1e10
    # optional outside information: a lower limit on the share of cases in the
    # community (e.g. official reports that cases were "predominately" there)
    # A steep penalty rather than a wall, so that starts outside the allowed
    # region are led into it; at the optimum the constraint holds (checked
    # and reported by the scripts that use it).
    floor = setting.get("min_community_share")
    penalty = 0.0
    if floor is not None:
        share = e2.sum() / max((e1 + e2).sum(), 1e-12)
        if share < floor:
            penalty = 1e5 * (floor - share) ** 2 + 10.0 * (floor - share)
    return -negbin_loglik(cases, e1 + e2, par["k"]) + penalty


# ---------------------------------------------------------------- fitting
def random_start(setting, rng, time_varying=False, hetero=False):
    """A random but sensible first guess for every parameter."""
    lo, hi = setting["N2eff_bounds"]
    if hi * 0.5 <= lo * 1.5:               # narrow range (e.g. N2eff held fixed)
        lo, hi = lo / 1.5, hi / 0.5
    start = dict(R0=rng.uniform(10, 20), theta=rng.uniform(0.1, 0.6),
                 s1=rng.uniform(0.002, 0.05),
                 N2eff=np.exp(rng.uniform(np.log(lo * 1.5), np.log(hi * 0.5))),
                 I0=np.exp(rng.uniform(np.log(0.5), np.log(10))),
                 k=rng.uniform(1, 10))
    if time_varying:
        t_lo, t_hi = setting["tc_bounds"]
        start["m"] = np.exp(rng.uniform(np.log(0.1), np.log(2)))
        start["tc"] = rng.uniform(t_lo + 7, t_hi - 7)
        start["w"] = rng.uniform(5, 40)
    if hetero:
        start["kappa"] = np.exp(rng.uniform(np.log(0.5), np.log(30)))
    return start


def fit(cases, setting, fixed=None, n_starts=6, warm_start=None, seed=1,
        time_varying=False, hetero=False, return_info=False):
    """Maximum-likelihood fit. Returns (parameters, log-likelihood), or
    (parameters, log-likelihood, info) with return_info=True.

    fixed        : parameters held at given values, e.g. {"R0": 15}
    warm_start   : a previous solution to try first (used in profiles)
    time_varying : also estimate a change in transmission (m, tc, w)
    hetero       : also estimate heterogeneity of susceptibility (kappa)
    info         : per-start log-likelihoods, whether the best run reported
                   convergence, and the free parameters that ended at a bound
    """
    fixed = dict(fixed or {})
    if not time_varying:
        for name in ("m", "tc", "w"):
            fixed.setdefault(name, NEUTRAL[name])
    if not hetero:
        fixed.setdefault("kappa", NEUTRAL["kappa"])
    rng = np.random.default_rng(seed)
    starts = []
    if warm_start is not None:
        starts.append({**NEUTRAL, **warm_start, **fixed})
    while len(starts) < n_starts:
        starts.append({**random_start(setting, rng, time_varying, hetero), **fixed})

    best, lls = None, []
    for start in starts:
        x0 = pack(start, setting, fixed)
        res = minimize(neg_loglik, x0, args=(cases, setting, fixed),
                       method="Nelder-Mead",
                       options=dict(maxiter=4000, xatol=1e-4, fatol=1e-5, adaptive=True))
        # polish the best runs with a restart from their own end point
        res2 = minimize(neg_loglik, res.x, args=(cases, setting, fixed),
                        method="Nelder-Mead",
                        options=dict(maxiter=2000, xatol=1e-5, fatol=1e-6, adaptive=True))
        if res2.fun <= res.fun:
            res = res2
        lls.append(-res.fun)
        if best is None or res.fun < best.fun:
            best = res
    par = unpack(best.x, setting, fixed)
    if return_info:
        info = dict(loglik_by_start=lls, converged=bool(best.success),
                    at_bound=at_bound(par, setting, fixed),
                    start_spread=max(lls) - sorted(lls)[-2] if len(lls) > 1 else 0.0)
        return par, -best.fun, info
    return par, -best.fun


# ---------------------------------------------------------------- summaries
def summaries(par, setting, cases):
    """Quantities we report for a fitted parameter set."""
    N1 = setting["N_general"]
    p1 = N1 / (N1 + par["N2eff"])
    eps2 = setting.get("eps2", EPS2)
    s2 = 1 - eps2 * setting["c22"]
    Rv = reproduction_number(par["R0"], par["theta"], p1, par["s1"], s2)
    s2_star = critical_s2(par["R0"], par["theta"], p1, par["s1"])
    x_star = critical_reduction(par["R0"], par["theta"], p1, par["s1"], s2)
    e1, e2 = run_model(par, setting, len(cases))
    out = dict(
        R0_theta=par["R0"] * par["theta"],            # within-network contacts
        Rv=Rv,                                        # reproduction number at the start
        c2_star=min(1.0, (1 - s2_star) / eps2),      # two-dose coverage the network needs
        share_susceptibles=max(0.0, 1 - s2_star / s2),  # h*: share of susceptibles to immunise
        x_star=x_star,                                # share of transmission to block (exact)
        one_minus_inv_Rv=1 - 1 / Rv,                  # small-community approximation of x*
        community_share=e2.sum() / (e1 + e2).sum(),  # model: share of cases in the network
        predicted_total=(e1 + e2).sum(),
        susceptibles_in_network=par["N2eff"] * s2,   # what the case total pins down
    )
    m = par.get("m", 1.0)
    if m != 1.0:
        x_after = critical_reduction(m * par["R0"], par["theta"], p1, par["s1"], s2)
        out.update(
            Rv_after=reproduction_number(m * par["R0"], par["theta"], p1, par["s1"], s2),
            x_star_after=x_after,
        )
    return out
