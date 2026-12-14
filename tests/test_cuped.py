import random

from causal.cuped import compare_with_and_without_cuped, correlation, cuped_adjust, fit_theta


def _correlated_pair(n, rho, seed, offset=0.0):
    rng = random.Random(seed)
    xs, ys = [], []
    for _ in range(n):
        x = rng.gauss(0, 1)
        noise = rng.gauss(0, 1)
        y = offset + rho * x + (1 - rho ** 2) ** 0.5 * noise
        xs.append(x)
        ys.append(y)
    return xs, ys


def test_fit_theta_recovers_known_slope():
    xs, ys = _correlated_pair(5000, rho=0.6, seed=1)
    theta = fit_theta(xs, ys)
    assert abs(theta - 0.6) < 0.05


def test_cuped_adjust_reduces_variance():
    xs, ys = _correlated_pair(3000, rho=0.7, seed=2)
    adjusted, theta = cuped_adjust(ys, xs)
    from causal.stats import variance
    assert variance(adjusted) < variance(ys)


def test_cuped_variance_reduction_matches_theoretical_one_minus_rho_squared():
    x_c, y_c = _correlated_pair(4000, rho=0.6, seed=3)
    x_t, y_t = _correlated_pair(4000, rho=0.6, seed=4, offset=0.1)
    result = compare_with_and_without_cuped(y_c, y_t, x_c, x_t)
    assert abs(result["measured_variance_reduction"] - result["theoretical_variance_reduction"]) < 0.03


def test_cuped_narrows_confidence_interval():
    x_c, y_c = _correlated_pair(2000, rho=0.65, seed=5)
    x_t, y_t = _correlated_pair(2000, rho=0.65, seed=6, offset=0.2)
    result = compare_with_and_without_cuped(y_c, y_t, x_c, x_t)
    assert result["ci_width_adjusted"] < result["ci_width_raw"]
    assert result["samples_needed_adjusted"] < result["samples_needed_raw"]


def test_zero_correlation_gives_near_zero_reduction():
    rng = random.Random(8)
    x_c = [rng.gauss(0, 1) for _ in range(2000)]
    y_c = [rng.gauss(0, 1) for _ in range(2000)]
    x_t = [rng.gauss(0, 1) for _ in range(2000)]
    y_t = [rng.gauss(0.1, 1) for _ in range(2000)]
    result = compare_with_and_without_cuped(y_c, y_t, x_c, x_t)
    assert abs(result["measured_variance_reduction"]) < 0.05
