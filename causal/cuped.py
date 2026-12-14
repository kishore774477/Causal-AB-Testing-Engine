"""CUPED (Controlled-experiment Using Pre-Experiment Data) variance
reduction. Theory (Deng et al., 2013) guarantees the adjusted outcome's
variance is exactly (1 - rho^2) * Var(Y), where rho is the correlation
between the outcome and the covariate -- verified in tests against that
closed-form prediction, not just "the CI looks tighter."
"""
from .stats import mean, variance, welch_t_test


def _covariance(xs, ys):
    mx, my = mean(xs), mean(ys)
    n = len(xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n - 1)


def correlation(xs, ys):
    cov = _covariance(xs, ys)
    sx, sy = variance(xs) ** 0.5, variance(ys) ** 0.5
    return cov / (sx * sy) if sx > 0 and sy > 0 else 0.0


def fit_theta(xs, ys):
    """theta = Cov(X, Y) / Var(X), the CUPED regression coefficient."""
    var_x = variance(xs)
    return _covariance(xs, ys) / var_x if var_x > 0 else 0.0


def cuped_adjust(ys, xs, theta=None):
    if theta is None:
        theta = fit_theta(xs, ys)
    x_bar = mean(xs)
    return [y - theta * (x - x_bar) for y, x in zip(ys, xs)], theta


def samples_needed_for_power(variance_value, effect_size, alpha=0.05, power=0.8):
    """Classic two-sample sample-size formula (per arm), using the normal
    approximation: n = 2 * ((z_a2 + z_b) * sigma / effect)^2.
    """
    from .stats import norm_ppf
    z_a2 = norm_ppf(1 - alpha / 2)
    z_b = norm_ppf(power)
    if effect_size == 0:
        return float("inf")
    return 2.0 * ((z_a2 + z_b) * (variance_value ** 0.5) / effect_size) ** 2


def compare_with_and_without_cuped(y_control, y_treat, x_control, x_treat, alpha=0.05):
    """Pools pre-experiment covariate data from both arms to estimate a
    single theta (standard CUPED practice -- the covariate must be
    unaffected by treatment, e.g. a pre-period metric), then reports the
    raw vs. CUPED-adjusted test, the measured variance reduction, and the
    theoretical prediction (1 - rho^2) for comparison.
    """
    pooled_y = list(y_control) + list(y_treat)
    pooled_x = list(x_control) + list(x_treat)
    theta = fit_theta(pooled_x, pooled_y)
    rho = correlation(pooled_x, pooled_y)

    raw_test = welch_t_test(y_control, y_treat, alpha)

    y_control_adj, _ = cuped_adjust(y_control, x_control, theta)
    y_treat_adj, _ = cuped_adjust(y_treat, x_treat, theta)
    adjusted_test = welch_t_test(y_control_adj, y_treat_adj, alpha)

    var_raw = variance(pooled_y)
    var_adj = variance(y_control_adj + y_treat_adj)
    measured_reduction = 1.0 - var_adj / var_raw if var_raw > 0 else 0.0
    theoretical_reduction = rho ** 2

    effect = abs(raw_test["diff"]) or 1.0
    n_needed_raw = samples_needed_for_power(var_raw, effect, alpha)
    n_needed_adj = samples_needed_for_power(var_adj, effect, alpha)

    return {
        "theta": theta, "rho": rho,
        "raw": raw_test, "adjusted": adjusted_test,
        "measured_variance_reduction": measured_reduction,
        "theoretical_variance_reduction": theoretical_reduction,
        "ci_width_raw": raw_test["ci_95"][1] - raw_test["ci_95"][0],
        "ci_width_adjusted": adjusted_test["ci_95"][1] - adjusted_test["ci_95"][0],
        "samples_needed_raw": n_needed_raw,
        "samples_needed_adjusted": n_needed_adj,
    }
