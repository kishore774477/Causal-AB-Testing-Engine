import random

from causal.stats import norm_cdf, norm_ppf, t_cdf, welch_t_test


def test_t_cdf_matches_published_t_table_two_sided_05_df10():
    # published two-sided alpha=0.05 critical value for df=10 is 2.228
    assert abs(t_cdf(2.228, 10) - 0.975) < 1e-3


def test_t_cdf_matches_published_t_table_one_sided_05_df10():
    assert abs(t_cdf(1.812, 10) - 0.95) < 1e-3


def test_t_cdf_approaches_normal_as_df_grows():
    assert abs(t_cdf(1.96, 100000) - norm_cdf(1.96)) < 1e-3


def test_t_cdf_symmetry_at_zero():
    assert abs(t_cdf(0, 15) - 0.5) < 1e-9


def test_norm_ppf_is_inverse_of_norm_cdf():
    for p in (0.01, 0.1, 0.5, 0.9, 0.99):
        z = norm_ppf(p)
        assert abs(norm_cdf(z) - p) < 1e-6


def test_norm_ppf_matches_known_critical_value():
    assert abs(norm_ppf(0.975) - 1.95996) < 1e-3


def test_welch_t_test_detects_known_difference():
    random.seed(1)
    a = [random.gauss(0.0, 1.0) for _ in range(500)]
    b = [random.gauss(1.0, 1.0) for _ in range(500)]
    result = welch_t_test(a, b)
    assert result["significant"] is True
    assert 0.7 < result["diff"] < 1.3


def test_welch_t_test_no_false_positive_under_null_with_large_n():
    random.seed(2)
    a = [random.gauss(0.0, 1.0) for _ in range(2000)]
    b = [random.gauss(0.0, 1.0) for _ in range(2000)]
    result = welch_t_test(a, b)
    assert result["significant"] is False


def test_welch_t_test_ci_contains_true_diff_most_of_the_time():
    random.seed(3)
    true_diff = 0.3
    hits = 0
    trials = 200
    for i in range(trials):
        a = [random.gauss(0.0, 1.0) for _ in range(60)]
        b = [random.gauss(true_diff, 1.0) for _ in range(60)]
        result = welch_t_test(a, b)
        lo, hi = result["ci_95"]
        if lo <= true_diff <= hi:
            hits += 1
    assert hits / trials > 0.90  # expect ~95% coverage, allow Monte Carlo slack
