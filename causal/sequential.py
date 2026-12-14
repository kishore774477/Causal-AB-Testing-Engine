"""O'Brien-Fleming group-sequential testing with Monte-Carlo-calibrated
stopping boundaries (no closed-form shortcut, no scipy): the boundary
constant for a given number of looks K is found by binary search so that
the *actual* simulated false-positive rate under the null hits the target
alpha. This is the textbook O'Brien & Fleming (1979) boundary shape
b_k = c * sqrt(K / k), calibrated rather than looked up from a table.
"""
import math
import random


def _max_abs_z_crosses(c, K, rng):
    """One simulated null trial: a standardized Brownian-motion path
    sampled at K equally spaced information fractions. Returns True if
    the O'Brien-Fleming boundary b_k = c*sqrt(K/k) is ever crossed.
    """
    cum = 0.0
    for k in range(1, K + 1):
        cum += rng.gauss(0.0, math.sqrt(1.0 / K))
        z_k = cum / math.sqrt(k / K)
        if abs(z_k) > c * math.sqrt(K / k):
            return True
    return False


def calibrate_obf_constant(K, alpha=0.05, n_sims=20000, seed=0, tol=0.002):
    """Binary-search the O'Brien-Fleming constant c so that
    P(boundary ever crossed | H0 true) ~= alpha, estimated by Monte Carlo.
    """
    rng = random.Random(seed)

    def empirical_alpha(c):
        hits = 0
        local_rng = random.Random(seed)
        for _ in range(n_sims):
            if _max_abs_z_crosses(c, K, local_rng):
                hits += 1
        return hits / n_sims

    lo, hi = 1.0, 5.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        a_mid = empirical_alpha(mid)
        if abs(a_mid - alpha) < tol:
            return mid, a_mid
        if a_mid > alpha:
            lo = mid  # too many false positives -> need a stricter (larger) boundary
        else:
            hi = mid
    return (lo + hi) / 2.0, empirical_alpha((lo + hi) / 2.0)


_CACHE = {}


def obf_boundaries(K, alpha=0.05, n_sims=20000, seed=0):
    """Returns (list_of_boundaries_z_1..z_K, calibrated_c, empirical_alpha)."""
    key = (K, alpha, n_sims, seed)
    if key not in _CACHE:
        c, emp_alpha = calibrate_obf_constant(K, alpha, n_sims, seed)
        boundaries = [c * math.sqrt(K / k) for k in range(1, K + 1)]
        _CACHE[key] = (boundaries, c, emp_alpha)
    return _CACHE[key]


class SequentialTest:
    """Tracks a two-sided group-sequential z-test across K planned looks."""

    def __init__(self, K, alpha=0.05, n_sims=20000, seed=0):
        self.K = K
        self.alpha = alpha
        self.boundaries, self.c, self.empirical_alpha = obf_boundaries(K, alpha, n_sims, seed)
        self.decisions = []

    def look(self, k, z_stat):
        """k is 1-indexed look number. Returns the decision for this look."""
        boundary = self.boundaries[k - 1]
        crossed = abs(z_stat) > boundary
        decision = {
            "look": k, "z_stat": z_stat, "boundary": boundary,
            "crossed": crossed,
            "action": "stop_reject" if crossed else ("stop_accept" if k == self.K else "continue"),
        }
        self.decisions.append(decision)
        return decision


def naive_vs_corrected_peeking_simulation(K=10, alpha=0.05, n_trials=5000, seed=42):
    """The headline demo: simulate n_trials experiments under a TRUE NULL
    (no real effect) with K interim looks each, and measure the empirical
    false-positive rate of two strategies:
      - naive: stop and declare "significant" the first time a plain
        two-sided z-test at each look crosses the fixed 1.96 threshold.
      - corrected: use the O'Brien-Fleming boundary instead.
    This reproduces the well-known "peeking inflates Type I error" result.
    """
    boundaries, c, _ = obf_boundaries(K, alpha)
    rng = random.Random(seed)
    naive_z = 1.959963984540054  # standard two-sided 0.05 critical z
    naive_false_positives = 0
    corrected_false_positives = 0
    for _ in range(n_trials):
        cum = 0.0
        naive_flagged = False
        corrected_flagged = False
        for k in range(1, K + 1):
            cum += rng.gauss(0.0, math.sqrt(1.0 / K))
            z_k = cum / math.sqrt(k / K)
            if not naive_flagged and abs(z_k) > naive_z:
                naive_flagged = True
            if not corrected_flagged and abs(z_k) > boundaries[k - 1]:
                corrected_flagged = True
        if naive_flagged:
            naive_false_positives += 1
        if corrected_flagged:
            corrected_false_positives += 1
    return {
        "K": K, "alpha": alpha, "n_trials": n_trials,
        "naive_false_positive_rate": naive_false_positives / n_trials,
        "corrected_false_positive_rate": corrected_false_positives / n_trials,
        "obf_constant": c,
        "boundaries": boundaries,
    }
