import pytest

from taxi_demand.config import load_config

CFG = load_config()
pytestmark = pytest.mark.skipif(not (CFG.artifacts_dir / "app" / "meta.json").exists(),
                                reason="run the pipeline and scripts/export_for_app.py first")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.backend.main import app

    with TestClient(app) as c:
        yield c


def test_health_and_meta(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["origins"] > 1000
    m = client.get("/api/meta").json()
    assert m["horizon"] == 4 and len(m["geojson"]["features"]) == 100


def test_demand_snapshot(client):
    r = client.get("/api/demand", params={"model": "xgboost", "h": 2, "i": 100}).json()
    assert r["i"] == 100 and len(r["cells"]) == client.get("/api/meta").json()["n_active"]
    c = r["cells"][0]
    assert c["lower"] <= c["pred"] <= c["upper"] + 1e-9


def test_series_and_errors(client):
    cell = client.get("/api/demand", params={"model": "xgboost"}).json()["cells"][0]["cell"]
    s = client.get(f"/api/cells/{cell}/series", params={"models": "xgboost,hist_avg", "days": 1}).json()
    assert len(s["actual"]) == 48 and set(s["models"]) == {"xgboost", "hist_avg"}
    assert client.get("/api/cells/99/series", params={"models": "xgboost"}).status_code == 404  # inactive cell (north-east corner)
    assert client.get("/api/demand", params={"model": "nope"}).status_code == 404


def test_live_forecast_matches_precomputed(client):
    """Live inference must reproduce the stored test prediction for the same origin."""
    snap = client.get("/api/demand", params={"model": "xgboost", "h": 1, "i": 200}).json()
    live = client.post("/api/forecast", json={"ts": snap["origin"], "model": "xgboost"}).json()
    assert live["origin"] == snap["origin"]
    stored = {c["cell"]: c["pred"] for c in snap["cells"]}
    for j, cell in enumerate(live["cells"]):
        assert live["pred"][0][j] == pytest.approx(stored[cell], abs=0.02)
    assert len(live["top_cells"]) == 10
