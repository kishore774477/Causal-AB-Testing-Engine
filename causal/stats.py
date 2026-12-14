"""From-scratch Welch's t-test, with a real Student-t CDF (regularized
incomplete beta function, Numerical Recipes continued-fraction algorithm) --
no scipy. Verified in tests against published t-table critical values.
"""
import math


def mean(xs):
    return sum(xs) / len(xs)


def variance(xs):
    m = mean(xs)
    n = len(xs)
    if n < 2:
        return 0.0
    return sum((x - m) ** 2 for x in xs) / (n - 1)


def _betacf(a, b, x, maxit=200, eps=3e-14):
    fpmin = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betai(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    """P(T <= t) for Student's t with `df` degrees of freedom."""
    if df <= 0:
        raise ValueError("df must be positive")
    x = df / (df + t * t)
    p_tail = 0.5 * _betai(df / 2.0, 0.5, x)
    return 1.0 - p_tail if t > 0 else p_tail


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_ppf(p, lo=-10.0, hi=10.0, tol=1e-10):
    """Inverse standard normal CDF via bisection (no scipy)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    while hi - lo > tol:
        mid = (lo + hi) / 2.0
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def welch_t_test(a, b, alpha=0.05):
    """Welch's unequal-variances t-test. Returns means, the test
    statistic, Welch-Satterthwaite df, two-sided p-value, and a
    (1 - alpha) confidence interval for the mean difference.
    """
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        raise ValueError("each sample needs at least 2 observations")
    mean_a, mean_b = mean(a), mean(b)
    var_a, var_b = variance(a), variance(b)
    se_a2, se_b2 = var_a / n_a, var_b / n_b
    se = math.sqrt(se_a2 + se_b2)
    diff = mean_b - mean_a
    t_stat = diff / se if se > 0 else 0.0
    if se > 0:
        df = (se_a2 + se_b2) ** 2 / (se_a2 ** 2 / (n_a - 1) + se_b2 ** 2 / (n_b - 1))
    else:
        df = n_a + n_b - 2
    p_value = 2.0 * (1.0 - t_cdf(abs(t_stat), df))
    # two-sided (1 - alpha) CI for the difference, using a normal
    # approximation to the t critical value (bisection on t_cdf)
    t_crit = _t_ppf(1.0 - alpha / 2.0, df)
    margin = t_crit * se
    return {
        "mean_a": mean_a, "mean_b": mean_b, "diff": diff,
        "se": se, "t_stat": t_stat, "df": df, "p_value": p_value,
        "ci_95": [diff - margin, diff + margin], "significant": p_value < alpha,
    }


def _t_ppf(p, df, lo=-50.0, hi=50.0, tol=1e-8):
    while hi - lo > tol:
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0
