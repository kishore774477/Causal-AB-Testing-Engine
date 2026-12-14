from causal.sequential import naive_vs_corrected_peeking_simulation, obf_boundaries


def test_obf_boundaries_are_decreasing_and_final_is_near_nominal_z():
    boundaries, c, emp_alpha = obf_boundaries(5, alpha=0.05, n_sims=4000)
    assert boundaries == sorted(boundaries, reverse=True)
    assert 1.5 < boundaries[-1] < 2.5  # final look's boundary should sit near the usual 1.96


def test_obf_calibration_achieves_target_alpha():
    boundaries, c, emp_alpha = obf_boundaries(8, alpha=0.05, n_sims=6000)
    assert abs(emp_alpha - 0.05) < 0.01


def test_naive_peeking_inflates_false_positive_rate_above_corrected():
    result = naive_vs_corrected_peeking_simulation(K=10, n_trials=4000)
    assert result["naive_false_positive_rate"] > result["corrected_false_positive_rate"]
    # the classic textbook result: naive continuous peeking pushes Type I error
    # well above the nominal 5%
    assert result["naive_false_positive_rate"] > 0.10
    assert abs(result["corrected_false_positive_rate"] - 0.05) < 0.03
