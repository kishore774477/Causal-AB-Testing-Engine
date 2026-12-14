from causal.dag import DAG, CANONICAL_EXAMPLES


def test_confounder_requires_adjustment():
    g = DAG(CANONICAL_EXAMPLES["confounder"]["edges"])
    assert g.check_backdoor_criterion("T", "Y", [])["valid"] is False
    assert g.check_backdoor_criterion("T", "Y", ["Z"])["valid"] is True


def test_mediator_must_not_be_adjusted_for():
    g = DAG(CANONICAL_EXAMPLES["mediator"]["edges"])
    assert g.check_backdoor_criterion("T", "Y", [])["valid"] is True
    result = g.check_backdoor_criterion("T", "Y", ["M"])
    assert result["valid"] is False
    assert "descendant" in result["reason"]


def test_collider_must_not_be_adjusted_for():
    g = DAG(CANONICAL_EXAMPLES["collider"]["edges"])
    assert g.check_backdoor_criterion("T", "Y", [])["valid"] is True
    assert g.check_backdoor_criterion("T", "Y", ["C"])["valid"] is False


def test_adjusting_for_a_collider_not_descended_from_treatment_opens_a_path():
    # T <- A -> C <- B -> Y, plus a direct T -> Y edge.
    edges = [["A", "T"], ["A", "C"], ["B", "C"], ["B", "Y"], ["T", "Y"]]
    g = DAG(edges)
    assert g.check_backdoor_criterion("T", "Y", [])["valid"] is True
    result = g.check_backdoor_criterion("T", "Y", ["C"])
    assert result["valid"] is False
    assert result["unblocked_paths"]
    assert g.check_backdoor_criterion("T", "Y", ["A"])["valid"] is True


def test_no_backdoor_path_at_all_is_trivially_valid():
    edges = [["T", "Y"]]
    g = DAG(edges)
    assert g.check_backdoor_criterion("T", "Y", [])["valid"] is True
