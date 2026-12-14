import numpy as np

from causal.uplift import LinearRegression, auuc, spearman_correlation, t_learner, x_learner


def _synthetic(seed, n=2000, treated_frac=0.5, noise_scale=1.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    treatment = (rng.random(n) < treated_frac).astype(int)
    true_tau = 2 + 3 * X[:, 0] - X[:, 1]
    baseline = 1 + 0.5 * X[:, 0] + 0.5 * X[:, 1]
    noise = rng.normal(scale=noise_scale, size=n)
    y = baseline + treatment * true_tau + noise
    return X, treatment, y, true_tau


def test_linear_regression_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = 3.0 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(scale=0.01, size=500)
    model = LinearRegression().fit(X, y)
    assert abs(model.coef_[0] - 3.0) < 0.05
    assert abs(model.coef_[1] - 2.0) < 0.05
    assert abs(model.coef_[2] - (-1.0)) < 0.05


def test_t_learner_uplift_correlates_strongly_with_true_effect():
    X, treatment, y, true_tau = _synthetic(seed=1)
    uplift, _, _ = t_learner(X, treatment, y)
    assert spearman_correlation(uplift, true_tau) > 0.95


def test_x_learner_also_correlates_strongly_with_true_effect():
    X, treatment, y, true_tau = _synthetic(seed=1)
    uplift = x_learner(X, treatment, y)
    assert spearman_correlation(uplift, true_tau) > 0.95


def test_x_learner_is_algebraically_identical_to_t_learner_for_a_linear_base_learner():
    """A genuine, verified finding, not a bug: with an OLS linear base
    learner, the X-learner's cross-imputed effect model is provably the
    same linear function as (model_treated - model_control), because
    subtracting one linear fit's predictions before re-fitting another
    linear model just shifts the intercept/slope by that same amount.
    The X-learner's usual edge over the T-learner requires a NONLINEAR
    base learner to break this identity -- see README Limitations.
    """
    X, treatment, y, _ = _synthetic(seed=5, treated_frac=0.1, n=600)
    uplift_t, _, _ = t_learner(X, treatment, y)
    uplift_x = x_learner(X, treatment, y)
    assert np.max(np.abs(uplift_t - uplift_x)) < 1e-6


def test_auuc_is_higher_for_a_good_predictor_than_a_random_one():
    X, treatment, y, true_tau = _synthetic(seed=2)
    uplift, _, _ = t_learner(X, treatment, y)
    rng = np.random.default_rng(9)
    random_scores = rng.normal(size=len(y))
    assert auuc(uplift, true_tau, treatment, y) > auuc(random_scores, true_tau, treatment, y)
