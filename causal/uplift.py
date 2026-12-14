"""Heterogeneous-treatment-effect (uplift) estimation: a from-scratch
OLS linear regression (closed-form normal equations, no sklearn) used as
the base learner for the T-learner and X-learner meta-algorithms (Kunzel
et al., 2019). Evaluated with AUUC (area under the uplift curve) and a
rank correlation against the ground-truth effect -- only possible here
because the demo data is synthetic and the true effect is known.
"""
import numpy as np


class LinearRegression:
    def __init__(self):
        self.coef_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        design = np.hstack([np.ones((X.shape[0], 1)), X])
        # normal equations with a small ridge term for numerical stability
        # when a group is small relative to the number of features
        xtx = design.T @ design + 1e-6 * np.eye(design.shape[1])
        self.coef_ = np.linalg.solve(xtx, design.T @ y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        design = np.hstack([np.ones((X.shape[0], 1)), X])
        return design @ self.coef_


def t_learner(X, treatment, y):
    X = np.asarray(X, dtype=float)
    treatment = np.asarray(treatment)
    y = np.asarray(y, dtype=float)
    model_treated = LinearRegression().fit(X[treatment == 1], y[treatment == 1])
    model_control = LinearRegression().fit(X[treatment == 0], y[treatment == 0])
    uplift = model_treated.predict(X) - model_control.predict(X)
    return uplift, model_treated, model_control


def x_learner(X, treatment, y, propensity=None):
    """X-learner: impute per-unit treatment effects on each arm using the
    *other* arm's outcome model, fit a model to each set of imputed
    effects, then blend the two with the propensity of treatment (here
    estimated as the empirical treated fraction, since the demo data uses
    simple randomization -- a real deployment would fit a propensity
    model instead).
    """
    X = np.asarray(X, dtype=float)
    treatment = np.asarray(treatment)
    y = np.asarray(y, dtype=float)
    _, model_treated, model_control = t_learner(X, treatment, y)

    X_t, y_t = X[treatment == 1], y[treatment == 1]
    X_c, y_c = X[treatment == 0], y[treatment == 0]
    tau_treated = y_t - model_control.predict(X_t)   # observed - counterfactual control
    tau_control = model_treated.predict(X_c) - y_c    # counterfactual treated - observed

    model_tau1 = LinearRegression().fit(X_t, tau_treated)
    model_tau0 = LinearRegression().fit(X_c, tau_control)

    g = propensity if propensity is not None else treatment.mean()
    uplift = g * model_tau0.predict(X) + (1 - g) * model_tau1.predict(X)
    return uplift


def auuc(uplift_scores, true_effect, treatment, y):
    """Area under the uplift curve: rank units by predicted uplift
    (descending), then track the cumulative *observed* incremental gain
    (treated outcome sum minus a population-rate-scaled control outcome
    sum) as more units are "targeted". Normalized by the number of units
    so different sample sizes are comparable.
    """
    order = np.argsort(-uplift_scores)
    treatment_sorted = treatment[order]
    y_sorted = y[order]
    n_t, n_c = treatment.sum(), (1 - treatment).sum()
    cum_gain = []
    cum_t_sum = 0.0
    cum_c_sum = 0.0
    running_t = 0
    running_c = 0
    for t, outcome in zip(treatment_sorted, y_sorted):
        if t == 1:
            cum_t_sum += outcome
            running_t += 1
        else:
            cum_c_sum += outcome
            running_c += 1
        t_rate = cum_t_sum / running_t if running_t else 0.0
        c_rate = cum_c_sum / running_c if running_c else 0.0
        gain = (t_rate - c_rate) * (running_t + running_c)
        cum_gain.append(gain)
    trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trapz(cum_gain) / len(cum_gain))


def spearman_correlation(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)

    def rank(v):
        order = np.argsort(v)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(v))
        return ranks

    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])
