"""API of the taxi simulator: each browser tab drives its own simulation session.

The client creates a session, then repeatedly asks for the next chunk of simulated time and
animates it. Sessions live in memory; the oldest one is dropped when there are too many.
"""
from __future__ import annotations

import json
import threading
import uuid
from collections import OrderedDict
from functools import lru_cache

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from taxi_demand.config import load_config
from taxi_demand.simulation import SimParams, Simulation, World
from taxi_demand.simulation.world import ORACLE

CFG = load_config()
SIM_CFG = dict(CFG["simulation"])
MAX_SESSIONS = 8
router = APIRouter(prefix="/api/simulation", tags=["simulation"])

_sessions: OrderedDict[str, tuple[Simulation, threading.Lock]] = OrderedDict()
_sessions_lock, _world_lock = threading.Lock(), threading.Lock()


@lru_cache(maxsize=1)
def _load_world() -> World:
    return World.load(CFG)


def world() -> World:
    if not World.available(CFG):
        raise HTTPException(503, "Chưa có dữ liệu mô phỏng - hãy chạy `python scripts/build_simulation.py`")
    with _world_lock:
        return _load_world()


def session(sid: str) -> tuple[Simulation, threading.Lock]:
    with _sessions_lock:
        if sid not in _sessions:
            raise HTTPException(404, "Phiên mô phỏng không còn tồn tại - hãy bắt đầu lại")
        _sessions.move_to_end(sid)
        return _sessions[sid]


class Scenario(BaseModel):
    start: str = Field("2016-06-15 17:00", examples=["2016-06-15 17:00"])
    duration_h: float = Field(4, ge=0.5, le=24)
    policy: str = Field("hybrid_residual", description="'none' or a forecast model used to reposition vacant taxis")
    fleet_size: int = Field(SIM_CFG["fleet_size"], ge=1, le=400)
    replay: bool = Field(True, description="replay the real June 2016 trips as customers")
    demand_scale: float = Field(1, ge=0.1, le=3)
    traffic_scale: float = Field(1, ge=0.5, le=3)
    max_wait_min: float = Field(SIM_CFG["max_wait_min"], ge=2, le=30)
    seed: int = Field(42, ge=0)


class Advance(BaseModel):
    seconds: float = Field(30, gt=0, le=3600)
    track: int | None = Field(None, description="taxi whose route is returned")
    animate: bool = Field(True, description="return positions every 5 s (at most 300 s per call)")

    @model_validator(mode="after")
    def _limit(self):
        if self.animate and self.seconds > 300:
            raise ValueError("at most 300 s per call with animate=true")
        return self


class NewCustomer(BaseModel):
    lat: float = Field(..., examples=[40.758])
    lon: float = Field(..., examples=[-73.9855])
    dest_lat: float | None = None
    dest_lon: float | None = None


@router.get("/meta")
def sim_meta():
    """Scenario limits and defaults, and the results of scripts/run_simulation.py if available."""
    w = world()
    f = CFG.artifacts_dir / "metrics" / "simulation_policies.csv"
    return {"start_min": str(w.first_start), "start_max": str(w.end - pd.Timedelta(minutes=30)),
            "defaults": Scenario().model_dump(), "policies": ["none", *(m for m in w.preds if m != ORACLE)],
            "experiment": json.loads(pd.read_csv(f).to_json(orient="records")) if f.exists() else []}


@router.post("/sessions")
def create(sc: Scenario):
    w = world()
    if sc.policy == ORACLE:
        raise HTTPException(422, "policy 'oracle' is only available in experiments")
    fixed = {k: v for k, v in SIM_CFG.items() if k not in ("fleet_size", "max_wait_min")}
    try:
        sim = Simulation(w, sc.start, SimParams(**fixed, **sc.model_dump(exclude={"start"})))
    except ValueError as e:
        raise HTTPException(422, str(e))
    sid = uuid.uuid4().hex[:12]
    with _sessions_lock:
        _sessions[sid] = (sim, threading.Lock())
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
    return {"id": sid, "scenario": sc.model_dump(), "start": str(sim.start), "t_end": sim.t_end,
            "pos": [sim.position(x, 0) for x in sim.taxis], "state": [x.state for x in sim.taxis], "stats": sim.stats()}


@router.post("/sessions/{sid}/advance")
def advance(sid: str, req: Advance):
    sim, lock = session(sid)
    with lock:
        out = sim.advance(req.seconds, req.track, req.animate)
        if sim.p.policy != "none" and not out["done"]:
            d = sim.world.expected_demand(sim.now, sim.p.policy)
            out["forecast"] = {int(c): round(float(v), 2) for c, v in zip(sim.world.cells, d)}
        return out


@router.post("/sessions/{sid}/customers")
def add_customer(sid: str, c: NewCustomer):
    """Add a customer by coordinates; the nearest vacant taxi is dispatched at the next matching round."""
    if (c.dest_lat is None) != (c.dest_lon is None):
        raise HTTPException(422, "Cần nhập đủ cả vĩ độ và kinh độ của điểm đến")
    sim, lock = session(sid)
    with lock:
        if sim.t >= sim.t_end:
            raise HTTPException(409, "Mô phỏng đã kết thúc")
        try:
            return sim.add_customer(c.lat, c.lon, None if c.dest_lat is None else (c.dest_lat, c.dest_lon)).as_dict()
        except ValueError as e:
            raise HTTPException(422, str(e))


@router.get("/sessions/{sid}/taxis/{taxi}")
def taxi_info(sid: str, taxi: int):
    sim, lock = session(sid)
    if not 0 <= taxi < len(sim.taxis):
        raise HTTPException(404, f"taxi {taxi} not found")
    with lock:
        return sim.describe(taxi)


@router.delete("/sessions/{sid}", status_code=204)
def delete(sid: str):
    with _sessions_lock:
        _sessions.pop(sid, None)
