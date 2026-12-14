# How much measles transmission to block: a two-group model of three US outbreaks, 2025–2026

Code, data and results for the paper *Early growth tells responders how much measles
transmission to block: three outbreaks in under-vaccinated US communities, 2025–2026*
(Bernard Frimpong and Phyllis Baaba French).

Everything is in Python. The paper itself is LaTeX and is kept out of this repository
until publication.

## What the code does

A two-group model (general population and an under-vaccinated community network) with
preferential mixing, a leaky vaccine and staged latent and infectious periods (4 + 4
stages, generation interval 12 days) is fitted to weekly case counts of three outbreaks:
West Texas (2025), Upstate South Carolina (2025–26) and Short Creek, Utah–Arizona
(2025–26). The analysis

- proves that immunising community susceptibles and isolating community cases must
  remove the same share `x*` of community transmission, and checks the formulas
  numerically;
- fits the model with a negative-binomial likelihood, a 200-replicate parametric
  bootstrap and profile likelihoods for R0;
- compares four explanations of how each outbreak ended (small network, response, both,
  uneven susceptibility) by AIC and bootstrap likelihood-ratio tests;
- estimates the target `1 − 1/R` from the growth of cases in the first weeks after
  detection;
- runs sensitivity analyses (fixed inputs, under-reporting, other case series, stochastic
  simulation);
- computes what vaccination, isolation and quarantine could have achieved (optimal control
  with weekly controls, L-BFGS-B with adjoint gradients; constant responses; delay).

## Scripts (run from the project folder, in order)

| Script | What it does | Time |
|---|---|---|
| `src/01_prepare_data.py` | builds the weekly series from the pinned JHU file | seconds |
| `src/02_check_reproduction_number.py` | 11 numerical checks of the model formulas | seconds |
| `src/03_parameter_table.py` | parameter table and critical-coverage figure | seconds |
| `src/04_fit_outbreaks.py` | main fits, seed checks, R0 profile, bootstrap, Texas coverage check, community-confined fits | ~25 min |
| `src/05_time_varying.py` | four explanations and bootstrap likelihood-ratio tests | ~70 min |
| `src/06_sensitivity.py` | sensitivity analyses and stochastic check | ~15 min |
| `src/07_control.py` | response analysis (`CONTROL_FIT=community80` for the community-confined fits) | ~6 min |
| `src/08_check_control.py` | 11 checks of the control code | seconds |
| `src/09_check_paper_numbers.py` | checks the numbers in the paper against `results/` | seconds |
| `src/10_realtime.py` | early-growth estimates and planning chart | seconds |
| `src/11_supplement_tables.py` | writes the Supplement's tables from `results/` (run after step 12) | seconds |
| `src/12_new_checks.py` | model-choice and power check, check of the early-growth estimate, smoothed South Carolina series, exact post-rash isolation | ~90 min |

Helper modules: `model.py` (model, reproduction number, target `x*`, Euler–Lotka),
`fastsim.py` (compiled solver and stochastic model), `fitting.py` (likelihood and fits),
`control.py` and `fastcontrol.py` (control problem; plain and compiled versions),
`parameters.py` (every input with its source), `figstyle.py` (figure style).

## Setup

```
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Data

Case counts: Johns Hopkins University US Measles Data Repository
(github.com/CSSEGISandData/measles_data; Ahmadi, Dong & Gardner, *JAMA* 2025,
doi:10.1001/jama.2025.17812), pinned to commit `c361b38` (23 October 2026).

| Outbreak | Series used | Weeks | Cases | Official total |
|---|---|---|---|---|
| West Texas, 2025 | Texas statewide, rash-onset week | 34 | 802 | 762 |
| Upstate SC, 2025–26 | Spartanburg + Cherokee + Greenville + Pickens, report week | 34 | 990 | 997 |
| Short Creek UT–AZ, 2025–26 | Southwest Utah HD + Mohave Co. AZ, report week | 50 | 550 | — |

## Main results (R0 held at 15; 95% bootstrap intervals)

| | West Texas | Upstate SC | Short Creek |
|---|---|---|---|
| R_v at the start | 2.51 [1.90, 3.39] | 1.90 [1.64, 3.56] | 1.39 [1.27, 1.91] |
| Share of community transmission to block, x* | 74.9% | 47.4% | 28.6% |
| Range of x* across the four explanations | 75–90% | 42–52% | 29–41% |
| Early-growth target, 1 − 1/R (4 weeks after detection; 8 at Short Creek) | 56% | 49% | 46% |

Full results are in `results/*.csv`; figures in `figures/`.
