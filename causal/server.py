from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .dag import DAG, CANONICAL_EXAMPLES
from .evaluate import cuped_demo, dag_demo, sequential_demo, uplift_demo
from .stats import welch_t_test

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"


class TTestRequest(BaseModel):
    control: List[float]
    treatment: List[float]
    alpha: float = 0.05


class DagEdge(BaseModel):
    parent: str
    child: str


class DagCheckRequest(BaseModel):
    edges: List[DagEdge]
    treatment: str
    outcome: str
    adjustment_set: List[str] = []


def create_app() -> FastAPI:
    app = FastAPI(title="Causal")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/api/meta")
    def meta():
        return {
            "name": "Causal",
            "engines": ["sequential-testing", "cuped", "uplift", "dag-backdoor"],
            "canonical_dag_examples": list(CANONICAL_EXAMPLES.keys()),
        }

    @app.post("/api/ttest")
    def ttest(req: TTestRequest):
        if len(req.control) < 2 or len(req.treatment) < 2:
            raise HTTPException(400, "each sample needs at least 2 observations")
        return welch_t_test(req.control, req.treatment, req.alpha)

    @app.get("/api/sequential/demo")
    def sequential_demo_endpoint(K: int = 10, n_trials: int = 5000):
        if not (2 <= K <= 20):
            raise HTTPException(400, "K must be between 2 and 20")
        return sequential_demo(K=K, n_trials=min(n_trials, 20000))

    @app.get("/api/cuped/demo")
    def cuped_demo_endpoint():
        return cuped_demo()

    @app.get("/api/uplift/demo")
    def uplift_demo_endpoint():
        return uplift_demo()

    @app.get("/api/dag/examples")
    def dag_examples():
        return dag_demo()

    @app.post("/api/dag/check")
    def dag_check(req: DagCheckRequest):
        if not req.edges:
            raise HTTPException(400, "a DAG needs at least one edge")
        edges = [(e.parent, e.child) for e in req.edges]
        graph = DAG(edges)
        if req.treatment not in graph.nodes or req.outcome not in graph.nodes:
            raise HTTPException(400, "treatment and outcome must both be nodes in the DAG")
        return graph.check_backdoor_criterion(req.treatment, req.outcome, req.adjustment_set)

    if WEB_DIR.exists():
        app.mount("/web", StaticFiles(directory=str(WEB_DIR)), name="web")

        @app.get("/")
        def index():
            return RedirectResponse(url="/web/index.html")

    return app


app = create_app()
