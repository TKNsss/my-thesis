import numpy as np
import pandas as pd
import pytest

from taxi_demand.config import load_config
from taxi_demand.simulation import RoadNetwork, SimParams, Simulation, World
from taxi_demand.simulation.engine import IDLE, TICK_S

CFG = load_config()
needs_data = pytest.mark.skipif(not World.available(CFG), reason="run scripts/build_simulation.py first")
START = "2016-06-15 17:00"


def test_road_network_one_way_and_geometry():
    """Square block A-B-C-D, one-way A->B->C->D->A, with a bend on A->B and a dead-end one-way exit."""
    at = {1: (40.70, -74.00), 9: (40.7005, -73.9995), 2: (40.70, -73.999), 3: (40.701, -73.999), 4: (40.701, -74.00), 5: (40.71, -74.00)}
    way = lambda nodes, **tags: {"type": "way", "nodes": nodes, "tags": {"highway": "residential", "oneway": "yes", **tags}}
    net = RoadNetwork.from_osm([{"type": "node", "id": i, "lat": a, "lon": b} for i, (a, b) in at.items()]
                               + [way([1, 9, 2]), way([2, 3]), way([3, 4]), way([4, 1]), way([4, 5]), way([1, 3], access="private")])
    assert net.n_nodes == 4                              # 9 is geometry, 5 cannot be left again
    a, b = (int(net.snap(*at[i])[0][0]) for i in (1, 2))
    t, pred = net.times_from(a)
    back, succ = net.times_to(a)
    assert 0 < t[b] < back[b]                            # going back means driving around the block
    path = net.path_from_succ(succ, b, a)
    assert len(path) == 4 and path[0] == b and path[-1] == a
    pts, times, dist, ids = net.polyline(net.path_from_pred(pred, a, b))
    assert len(pts) == 3 and ids.tolist() == [a, -1, b]
    assert times[-1] == pytest.approx(t[b]) and np.all(np.diff(dist) > 0)


@pytest.fixture(scope="module")
def world():
    return World.load(CFG)


@needs_data
def test_forecast_uses_only_the_past(world):
    """At 17:10 the last complete slot is 16:30, so its forecast must be used."""
    i = world.origin_ts.get_loc(pd.Timestamp("2016-06-15 16:30"))
    p = world.preds["hist_avg"][i]
    assert world.expected_demand(pd.Timestamp("2016-06-15 17:10"), "hist_avg") == pytest.approx(p[0] * 2 / 3 + p[1] / 3)


@needs_data
@pytest.mark.parametrize("policy", ["none", "hybrid_residual"])
def test_bookkeeping_and_no_teleporting(world, policy):
    sim = Simulation(world, START, SimParams(fleet_size=60, policy=policy))
    prev, customers, signals = None, {}, set()
    for _ in range(12):
        r = sim.advance(300)
        customers |= {c["id"]: c for c in r["customers"]}
        signals |= {e["type"] for e in r["events"]}
        pos = np.array(r["pos"])
        pos = pos if prev is None else np.concatenate([prev[None], pos])
        step = np.hypot(np.diff(pos[..., 0], axis=0) * 111_320, np.diff(pos[..., 1], axis=0) * 84_300)
        assert step.max() < 70 / 3.6 * TICK_S * 1.5      # never faster than a free motorway
        prev = pos[-1]
    st = sim.stats()
    on_trip = sum(x.customer is not None for x in sim.taxis)
    assert st["requests"] == st["served"] + st["lost"] + st["waiting"] + on_trip and st["served"] > 50
    for c in customers.values():
        times = [c[k] for k in ("t_request", "t_assigned", "t_pickup", "t_dropoff") if c[k] is not None]
        assert times == sorted(times)
        if c["t_pickup"] is not None:
            assert c["t_pickup"] - c["t_request"] <= sim.p.max_wait_min * 60 + 60
    assert ("reposition" in signals) == (policy != "none")


@needs_data
def test_same_seed_same_customers_for_every_policy(world):
    a, b = (Simulation(world, START, SimParams(policy=p, demand_scale=1.5, duration_h=2)) for p in ("none", "xgboost"))
    assert np.array_equal(a._future_t, b._future_t) and [x.node for x in a.taxis] == [x.node for x in b.taxis]
    base = Simulation(world, START, SimParams(duration_h=2))
    assert len(a._future_t) == pytest.approx(1.5 * len(base._future_t), rel=0.1)
    a.run(3600), b.run(3600)
    assert a.requests == b.requests


@needs_data
def test_added_customer_is_served(world):
    sim = Simulation(world, START, SimParams(fleet_size=3, replay=False))
    c = sim.add_customer(40.7580, -73.9855, dest=(40.7127, -74.0059))
    events = []
    while c.t_dropoff is None or any(x.state != IDLE for x in sim.taxis):
        events += sim.advance(60)["events"]
    assert [e["type"] for e in events] == ["request", "assigned", "pickup", "dropoff"]
    x = sim.taxis[c.taxi]
    assert x.trips == 1 and x.node == c.d_node and x.occupied_m > 4000
    with pytest.raises(ValueError):
        sim.add_customer(40.7300, -74.0250)              # in the Hudson river


@needs_data
def test_simulation_api():
    from fastapi.testclient import TestClient
    from app.backend.main import app

    with TestClient(app) as client:
        meta = client.get("/api/simulation/meta").json()
        assert "hybrid_residual" in meta["policies"] and "oracle" not in meta["policies"]
        s = client.post("/api/simulation/sessions", json={**meta["defaults"], "fleet_size": 20, "duration_h": 0.5}).json()
        url = f"/api/simulation/sessions/{s['id']}"
        assert len(s["pos"]) == 20
        assert client.post(f"{url}/customers", json={"lat": 40.758, "lon": -73.9855}).json()["manual"] is True
        assert client.post(f"{url}/customers", json={"lat": 40.0, "lon": -73.9855}).status_code == 422
        r = client.post(f"{url}/advance", json={"seconds": 60, "track": 0}).json()
        assert len(r["times"]) == len(r["pos"]) == 60 // TICK_S and len(r["forecast"]) == 36 and r["track"]["taxi"] == 0
        assert client.post(f"{url}/advance", json={"seconds": 3600}).status_code == 422       # too long to animate
        assert client.post(f"{url}/advance", json={"seconds": 3600, "animate": False}).json()["done"] is True
        assert client.post(f"{url}/customers", json={"lat": 40.758, "lon": -73.9855}).status_code == 409
        assert client.delete(url).status_code == 204 and client.get(f"{url}/taxis/0").status_code == 404
        assert client.post("/api/simulation/sessions", json={"start": "2016-05-01 10:00"}).status_code == 422
