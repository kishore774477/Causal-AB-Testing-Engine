# Causal — A/B Testing & Causal Inference Engine

**Day 32 of 48** — Week 5 of Phase 2 (Classical & Statistical ML Depth). Four from-scratch statistical
engines a senior data-science interview actually tests for: group-sequential testing with alpha-spending
(so you can peek without inflating false positives), CUPED variance reduction, T-learner/X-learner uplift
modeling, and a Pearl backdoor-criterion DAG checker — with no Qwen/Ollama call anywhere in this one,
deliberately. See "The AI question" below.

Open: http://127.0.0.1:8410 · API docs: http://127.0.0.1:8410/docs

## What makes it different

| | A typical "A/B testing dashboard" demo | Causal |
|---|---|---|
| Significance testing | Calls `scipy.stats.ttest_ind` | Welch's t-test built from scratch, including a real Student-t CDF (regularized incomplete beta function, no scipy) — verified against published t-table critical values |
| Continuous monitoring | Ignored, or "just check the p-value whenever" | Simulates the actual consequence: naive peeking vs. a Monte-Carlo-**calibrated** O'Brien-Fleming boundary, measured on thousands of null-hypothesis trials |
| Variance reduction | Asserted as "CUPED makes tests faster" | Measured against the theoretical `1 - rho²` prediction from the original paper, on real synthetic data |
| Heterogeneous effects | A single "lift %" number | Real T-learner/X-learner uplift estimation, evaluated with AUUC and correlation against a *known* synthetic ground truth — plus an honest, tested finding about when the two are mathematically the same |
| Confounding | Not addressed, or "control for everything" | A real implementation of Pearl's backdoor criterion over an arbitrary DAG — not a lookup table — verified against the three canonical textbook graphs (confounder, mediator, collider) |

## What you build (per the plan card)

- `causal/stats.py` — Welch's unequal-variance t-test, with a from-scratch Student-t CDF (Numerical
  Recipes continued-fraction incomplete beta function) and a bisection-based normal/t quantile function.
- `causal/sequential.py` — O'Brien-Fleming group-sequential boundaries, calibrated by Monte Carlo (binary
  search for the boundary constant that hits the target false-positive rate under simulated null data),
  plus the headline naive-vs-corrected peeking simulation.
- `causal/cuped.py` — CUPED adjustment, pooled-theta estimation, and a sample-size/power calculator.
- `causal/uplift.py` — a from-scratch closed-form OLS linear regression (normal equations), used as the
  base learner for T-learner and X-learner uplift estimation, plus AUUC and rank-correlation evaluation.
- `causal/dag.py` — a `DAG` class with simple-path enumeration, collider detection, d-separation, and
  Pearl's backdoor criterion, plus three canonical worked examples.
- `causal/evaluate.py` — builds every number shown in the dashboard and this README from an actual run,
  cached once per process.

## The AI question

Every optional-LLM project in this series (and, from Phase 2 onward, every optional-local-Ollama project)
falls back to deterministic logic when no model is available, and reaches for one only where it adds
genuine value. This project reaches for one nowhere: every number here — a p-value, a variance-reduction
percentage, an uplift estimate, a backdoor-criterion verdict — has one textbook-correct answer, computed
by a formula, not a judgment call an LLM could usefully assist with. The same reasoning Lattice (Day 26)
used for migration advice applies here even more directly: a confidently-worded but subtly wrong
explanation of *why* a test is significant would be actively harmful in a tool whose entire purpose is
statistical rigor.

## Quickstart

```powershell
start.bat
```
or
```powershell
cd "Causal-AB-Testing-Engine"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

## Run the tests

```powershell
python -m pytest -q
```
36 tests: the t-distribution CDF against published t-table values and its convergence to the normal
distribution as df grows; Welch's test's false-positive rate under the null and confidence-interval
coverage over 200 simulated trials; the O'Brien-Fleming calibration's achieved false-positive rate and
the full naive-vs-corrected peeking simulation; CUPED's measured variance reduction against the
theoretical `1 - rho²` prediction; the linear regression's recovered coefficients against known
ground truth; the T-learner/X-learner's correlation with a known synthetic effect and their proven
algebraic identity for a linear base learner; and the DAG checker against the three canonical examples
plus a fourth hand-built graph testing collider-opening specifically.

## What this project found, including the parts that were less clean than hoped

- **Naive continuous peeking inflates the false-positive rate to about 20%, four times the nominal 5%.**
  Across 5,000 simulated experiments with a true null effect and 10 interim looks each, stopping as soon
  as a plain two-sided z-test crosses 1.96 falsely declared "significant" 20.2% of the time; the
  Monte-Carlo-calibrated O'Brien-Fleming boundary held it at 4.8% — both numbers from one `evaluate.py`
  run, not textbook citations.
- **The O'Brien-Fleming boundary constant isn't looked up from a table — it's found by binary search**
  against the empirical false-positive rate of 20,000+ simulated null trials per candidate constant. For
  10 looks at alpha=0.05 this converges to a constant of ~2.09, giving boundaries that start near 4.5
  standard deviations at the first look and relax to the familiar ~1.96 only at the final one.
- **CUPED's theoretical guarantee held almost exactly on real data**: with a pre-experiment covariate
  correlated at rho=0.61 with the outcome, the measured variance reduction was 36.8% against a
  theoretical prediction of 37.0% (`1 - rho²`) — confidence interval width dropped from 0.123 to 0.097,
  and the required sample size for the same statistical power dropped from 427 to 270 per arm.
- **The X-learner turned out to be algebraically identical to the T-learner, to 9 decimal places, when
  the base learner is plain OLS linear regression — not a bug, a provable mathematical fact.** Subtracting
  one linear fit's predictions from the outcome before re-fitting another linear model on the residual
  just shifts the second model's intercept and slope by exactly the amount subtracted, so the X-learner's
  cross-imputed effect functions collapse to the same `model_treated - model_control` function the
  T-learner computes directly — verified with a dedicated test, across several treatment-imbalance and
  noise regimes, with the maximum observed difference landing at 6×10⁻⁹ (floating-point noise). This
  explains something the applied-ML blog posts rarely spell out explicitly: the X-learner's well-known
  advantage over the T-learner under treatment-group imbalance requires a **nonlinear** base learner
  (trees, kernel methods) to actually manifest — with a linear model, there's nothing for the X-learner's
  extra machinery to improve on.
- **Both uplift estimators correlate with the true synthetic effect at 0.9999** on a 2,000-unit balanced
  dataset with a linear heterogeneous-effect function — expected, since OLS exactly recovers a correctly
  specified linear model given enough data; this isn't evidence the method is flawless, just that the
  demo's DGP is the regime where linear uplift modeling is easiest.
- **The backdoor checker correctly distinguishes "no adjustment needed" from "adjustment forbidden"** —
  both the mediator and collider canonical examples report the empty set as valid, but flag their
  respective single-node adjustment as invalid for two different underlying reasons (one is a descendant
  of treatment; a specifically-constructed fourth test case where the collider is *not* a descendant of
  treatment confirms the path-blocking logic, not just the simpler descendant check, actually fires).

## Limitations

- **Synthetic data only.** Every demo number comes from data generated with a known ground-truth
  effect, by design — that's what makes "does the measured number match the theoretical prediction"
  checkable at all. None of this has been run against a real production experimentation pipeline.
- **The O'Brien-Fleming design assumes equal-sized information increments between looks.** A real
  experimentation platform supporting arbitrary peeking times needs a continuous alpha-spending function
  (Lan-DeMets), which this doesn't implement.
- **Uplift modeling uses one base learner (OLS).** As documented above, this is precisely why the
  X-learner shows no advantage here — a real deployment evaluating base-learner choice would need to add
  a nonlinear option (trees, at minimum) to see the X-learner's actual benefit.
- **The DAG checker takes the causal graph as given.** It correctly applies the backdoor criterion to
  whatever DAG you provide, but discovering the *correct* DAG from data or domain knowledge is a separate,
  much harder problem this project doesn't attempt.
- **The X-learner's propensity term uses the empirical treated fraction, not a fitted propensity model.**
  Correct for this project's randomized-assignment synthetic data, but a real observational study would
  need an actual propensity model (e.g. logistic regression) instead.
