"""Builds the demo numbers shown in the dashboard and the README, all
from actual runs of the engines in this package -- nothing here is a
hand-typed placeholder number.
"""
import numpy as np

from .cuped import compare_with_and_without_cuped
from .dag import CANONICAL_EXAMPLES, DAG
from .sequential import naive_vs_corrected_peeking_simulation
from .uplift import auuc, spearman_correlation, t_learner, x_learner

_CACHE = {}


def sequential_demo(K=10, n_trials=5000, seed=42):
    key = ("sequential", K, n_trials, seed)
    if key not in _CACHE:
        _CACHE[key] = naive_vs_corrected_peeking_simulation(K=K, n_trials=n_trials, seed=seed)
    return _CACHE[key]


def cuped_demo(seed=7, n=2000, rho=0.6, effect=0.2):
    key = ("cuped", seed, n, rho, effect)
    if key not in _CACHE:
        rng = np.random.default_rng(seed)
        x_control = rng.normal(size=n)
        noise_c = rng.normal(size=n)
        y_control = rho * x_control + (1 - rho ** 2) ** 0.5 * noise_c

        x_treat = rng.normal(size=n)
        noise_t = rng.normal(size=n)
        y_treat = effect + rho * x_treat + (1 - rho ** 2) ** 0.5 * noise_t

        result = compare_with_and_without_cuped(
            y_control.tolist(), y_treat.tolist(), x_control.tolist(), x_treat.tolist()
        )
        result["true_rho"] = rho
        result["true_effect"] = effect
        _CACHE[key] = result
    return _CACHE[key]


def uplift_demo(seed=3, n=2000, treated_frac=0.5, noise_scale=1.0):
    key = ("uplift", seed, n, treated_frac, noise_scale)
    if key not in _CACHE:
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, 2))
        treatment = (rng.random(n) < treated_frac).astype(int)
        true_tau = 2 + 3 * X[:, 0] - X[:, 1]
        baseline = 1 + 0.5 * X[:, 0] + 0.5 * X[:, 1]
        noise = rng.normal(scale=noise_scale, size=n)
        y = baseline + treatment * true_tau + noise

        uplift_t, _, _ = t_learner(X, treatment, y)
        uplift_x = x_learner(X, treatment, y)
        max_abs_diff = float(np.max(np.abs(uplift_t - uplift_x)))

        _CACHE[key] = {
            "n": n, "treated_frac": treated_frac, "noise_scale": noise_scale,
            "t_learner_corr_with_truth": spearman_correlation(uplift_t, true_tau),
            "x_learner_corr_with_truth": spearman_correlation(uplift_x, true_tau),
            "t_learner_auuc": auuc(uplift_t, true_tau, treatment, y),
            "x_learner_auuc": auuc(uplift_x, true_tau, treatment, y),
            "max_abs_diff_t_vs_x": max_abs_diff,
            "sample_predictions": [
                {"true_tau": float(true_tau[i]), "t_learner": float(uplift_t[i]), "x_learner": float(uplift_x[i])}
                for i in range(10)
            ],
        }
    return _CACHE[key]


def dag_demo():
    out = {}
    for name, ex in CANONICAL_EXAMPLES.items():
        g = DAG(ex["edges"])
        out[name] = {
            "edges": ex["edges"], "treatment": ex["treatment"], "outcome": ex["outcome"],
            "description": ex["description"],
            "valid_adjustment": ex["valid_adjustment"],
            "valid_adjustment_result": g.check_backdoor_criterion(
                ex["treatment"], ex["outcome"], ex["valid_adjustment"]
            ),
            "invalid_adjustment": ex["invalid_adjustment"],
            "invalid_adjustment_result": (
                g.check_backdoor_criterion(ex["treatment"], ex["outcome"], ex["invalid_adjustment"])
                if ex["invalid_adjustment"] else None
            ),
        }
    return out


def run_all():
    return {
        "sequential": sequential_demo(),
        "cuped": cuped_demo(),
        "uplift": uplift_demo(),
        "dag": dag_demo(),
    }
