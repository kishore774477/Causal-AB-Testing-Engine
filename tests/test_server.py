from fastapi.testclient import TestClient

from causal.server import create_app

client = TestClient(create_app())


def test_meta():
    r = client.get("/api/meta")
    assert r.status_code == 200
    assert r.json()["name"] == "Causal"


def test_ttest_endpoint():
    r = client.post("/api/ttest", json={"control": [1.0] * 10, "treatment": [1.0] * 10})
    assert r.status_code == 200
    assert r.json()["p_value"] == 1.0 or r.json()["significant"] is False


def test_ttest_rejects_too_few_observations():
    r = client.post("/api/ttest", json={"control": [1.0], "treatment": [1.0, 2.0]})
    assert r.status_code == 400


def test_sequential_demo_endpoint():
    r = client.get("/api/sequential/demo?K=6&n_trials=500")
    assert r.status_code == 200
    body = r.json()
    assert body["K"] == 6
    assert "naive_false_positive_rate" in body


def test_cuped_demo_endpoint():
    r = client.get("/api/cuped/demo")
    assert r.status_code == 200
    assert "measured_variance_reduction" in r.json()


def test_uplift_demo_endpoint():
    r = client.get("/api/uplift/demo")
    assert r.status_code == 200
    assert "t_learner_corr_with_truth" in r.json()


def test_dag_examples_endpoint():
    r = client.get("/api/dag/examples")
    assert r.status_code == 200
    assert "confounder" in r.json()


def test_dag_check_endpoint_valid():
    payload = {
        "edges": [{"parent": "Z", "child": "T"}, {"parent": "Z", "child": "Y"}, {"parent": "T", "child": "Y"}],
        "treatment": "T", "outcome": "Y", "adjustment_set": ["Z"],
    }
    r = client.post("/api/dag/check", json=payload)
    assert r.status_code == 200
    assert r.json()["valid"] is True


def test_dag_check_endpoint_rejects_unknown_node():
    payload = {
        "edges": [{"parent": "Z", "child": "T"}],
        "treatment": "T", "outcome": "NOT_A_NODE", "adjustment_set": [],
    }
    r = client.post("/api/dag/check", json=payload)
    assert r.status_code == 400
