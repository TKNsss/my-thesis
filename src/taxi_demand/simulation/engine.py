"""Taxi fleet simulation on the real road network.

Taxi cycle:
    IDLE -> (assigned) TO_PICKUP -> BOARDING -> OCCUPIED -> DROPPING -> signal "free" -> IDLE
    IDLE -> REPOSITIONING -> IDLE          towards cells where the forecast exceeds the taxi supply

Every change is also recorded as an event ("signal"): request, assigned, pickup, dropoff, reposition, lost.
Time is in seconds since the start of the simulation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .world import World

IDLE, REPOSITIONING, TO_PICKUP, BOARDING, OCCUPIED, DROPPING = range(6)
STATES = ["idle", "repositioning", "to_pickup", "boarding", "occupied", "dropping"]
TICK_S = 5
FAR = 1e7                   # cost of a forbidden taxi-customer pair
MANUAL_BONUS = 1e5          # customers added by the user are matched first


@dataclass
class SimParams:
    fleet_size: int = 120
    max_wait_min: float = 10
    boarding_s: float = 45
    dropoff_s: float = 30
    dispatch_every_s: int = 10
    reposition_every_s: int = 300
    reposition_max_min: float = 12
    policy: str = "none"            # "none" or the name of a forecast model
    replay: bool = True             # replay the real June trips as customers
    demand_scale: float = 1.0       # 1 = real number of customers, 2 = twice as many, ...
    traffic_scale: float = 1.0      # multiplies travel times: 1 = calibrated traffic, 1.5 = 50% slower
    duration_h: float | None = None
    seed: int = 42


@dataclass
class Customer:
    id: int
    t_request: float
    origin: tuple[float, float]
    dest: tuple[float, float]
    o_node: int
    d_node: int
    manual: bool = False
    taxi: int | None = None
    t_assigned: float | None = None
    t_pickup: float | None = None       # taxi arrives at the customer
    t_dropoff: float | None = None      # taxi arrives at the destination
    t_lost: float | None = None
    to_me: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)   # cached routing tree

    def as_dict(self) -> dict[str, Any]:
        r = lambda x: None if x is None else round(x, 1)
        return {"id": self.id, "manual": self.manual, "taxi": self.taxi,
                "origin": [round(c, 5) for c in self.origin], "dest": [round(c, 5) for c in self.dest],
                "t_request": r(self.t_request), "t_assigned": r(self.t_assigned), "t_pickup": r(self.t_pickup),
                "t_dropoff": r(self.t_dropoff), "t_lost": r(self.t_lost)}


@dataclass
class Leg:
    """A drive: position as a function of time."""
    pts: np.ndarray         # (P, 2)
    t: np.ndarray           # (P,) arrival time at each point
    dist: np.ndarray        # (P,) metres from the start of the leg
    nodes: np.ndarray       # (P,) road node at each point, -1 between nodes

    def at(self, t) -> np.ndarray:
        return np.stack([np.interp(t, self.t, self.pts[:, 0]), np.interp(t, self.t, self.pts[:, 1])], axis=-1)

    def next_node(self, t: float) -> int:
        """Index of the first road node still ahead at time t: where a moving taxi can change route."""
        k = int(np.searchsorted(self.t, t))
        while k < len(self.t) - 1 and self.nodes[k] < 0:
            k += 1
        return min(k, len(self.t) - 1)


@dataclass
class Taxi:
    id: int
    node: int                           # where it stands, or the end of its current leg
    state: int = IDLE
    until: float = np.inf               # end of the current state
    since: float = 0.0
    leg: Leg | None = None
    customer: Customer | None = None
    trips: int = 0
    empty_m: float = 0.0
    occupied_m: float = 0.0
    occupied_s: float = 0.0


class Simulation:
    def __init__(self, world: World, start: str | pd.Timestamp, params: SimParams | None = None):
        self.world, self.p = world, params or SimParams()
        self.start = pd.Timestamp(start)
        if not world.first_start <= self.start < world.end:
            raise ValueError(f"start must be between {world.first_start} and {world.end}")
        if self.p.policy != "none" and self.p.policy not in world.preds:
            raise ValueError(f"unknown policy '{self.p.policy}'")
        self.t = 0.0
        self.t_end = (world.end - self.start).total_seconds()
        if self.p.duration_h:
            self.t_end = min(self.t_end, self.p.duration_h * 3600)
        self.rng = np.random.default_rng(self.p.seed)

        tr = world.trips
        s = (tr.pickup_datetime - self.start).dt.total_seconds().to_numpy()
        first = int(np.searchsorted(s, 0))
        self._future_i, self._future_t = self._customer_stream(s, first)
        self._next = 0

        # The fleet starts where real taxis dropped customers off during the last hours
        recent = tr.d_node.to_numpy()[max(0, first - 500):first]
        nodes = self.rng.choice(recent if len(recent) else tr.d_node.to_numpy()[:500], self.p.fleet_size)
        self.taxis = [Taxi(i, int(n)) for i, n in enumerate(nodes)]

        self.customers: dict[int, Customer] = {}        # waiting, assigned or on board
        self.waiting: list[Customer] = []
        self.events: list[dict[str, Any]] = []
        self._finished: list[Customer] = []
        self._ids = 0
        self.served = self.lost = self.requests = 0
        self.waits: list[float] = []
        self.node_cell = world.grid.assign(world.roads.lat, world.roads.lon)[2]
        self._cell_pos = {int(c): j for j, c in enumerate(world.cells)}

    def _customer_stream(self, seconds: np.ndarray, first: int) -> tuple[np.ndarray, np.ndarray]:
        """Trip rows to replay and their request times. Same seed -> same customers, whatever the policy."""
        if not self.p.replay:
            return np.empty(0, dtype=int), np.empty(0)
        last = int(np.searchsorted(seconds, self.t_end))
        rows, t = np.arange(first, last), seconds[first:last]
        scale = self.p.demand_scale
        if scale != 1:
            rng = np.random.default_rng(self.p.seed + 1)
            copies = int(scale) + (rng.random(len(rows)) < scale % 1)
            # the first copy keeps its real time, extra copies are moved by up to 10 minutes
            extra = np.repeat(np.arange(len(rows)), np.maximum(copies - 1, 0))
            t = np.r_[t[copies > 0], np.clip(t[extra] + rng.uniform(-600, 600, len(extra)), 0, self.t_end)]
            rows = np.r_[rows[copies > 0], rows[extra]]
            order = np.argsort(t, kind="stable")
            rows, t = rows[order], t[order]
        return rows, t

    # ---- helpers -------------------------------------------------------------
    @property
    def now(self) -> pd.Timestamp:
        return self.start + pd.Timedelta(seconds=self.t)

    def _factor(self) -> float:
        return self.world.travel_factor(self.now) * self.p.traffic_scale

    def position(self, taxi: Taxi, t: float) -> tuple[float, float]:
        if taxi.leg is not None:
            return tuple(float(x) for x in taxi.leg.at(t))
        r = self.world.roads
        return float(r.lat[taxi.node]), float(r.lon[taxi.node])

    def _event(self, t: float, kind: str, taxi: Taxi | None = None, customer: Customer | None = None, **extra) -> None:
        lat, lon = self.position(taxi, t) if taxi is not None and kind != "assigned" else customer.origin
        self.events.append({"t": round(t, 1), "type": kind, "taxi": None if taxi is None else taxi.id,
                            "customer": None if customer is None else customer.id,
                            "lat": round(lat, 5), "lon": round(lon, 5), **extra})

    def _set(self, taxi: Taxi, state: int, t: float, until: float = np.inf) -> None:
        taxi.state, taxi.since, taxi.until = state, t, until

    def _where(self, taxi: Taxi, t: float) -> tuple[int, float]:
        """Node from which a taxi can be routed and the seconds needed to reach it."""
        if taxi.leg is None:
            return taxi.node, 0.0
        k = taxi.leg.next_node(t)
        return int(taxi.leg.nodes[k]), max(0.0, float(taxi.leg.t[k]) - t)

    def _distances(self, taxi: Taxi, t: float) -> tuple[float, float]:
        """(empty, occupied) metres driven so far, including the current drive."""
        d = 0.0 if taxi.leg is None else float(np.interp(t, taxi.leg.t, taxi.leg.dist))
        return (taxi.empty_m, taxi.occupied_m + d) if taxi.state == OCCUPIED else (taxi.empty_m + d, taxi.occupied_m)

    def _add_distance(self, taxi: Taxi, t: float) -> None:
        taxi.empty_m, taxi.occupied_m = self._distances(taxi, t)

    def _drive(self, taxi: Taxi, state: int, t: float, path: list[int]) -> None:
        """Start driving along ``path``; a taxi already moving first finishes its current road segment."""
        f = self._factor()
        pts, ts, dist, ids = self.world.roads.polyline(path)
        ts = ts * f + t
        if taxi.leg is not None:
            old, k = taxi.leg, taxi.leg.next_node(t)
            i = min(int(np.searchsorted(old.t, t, side="right")), k)
            d_now = float(np.interp(t, old.t, old.dist))
            self._add_distance(taxi, t)
            lead = max(0.0, float(old.t[k]) - t)
            d_lead = float(old.dist[k]) - d_now
            pts = np.vstack([old.at(t)[None], old.pts[i:k], pts])
            ts = np.r_[t, old.t[i:k], ts + lead]
            dist = np.r_[0.0, old.dist[i:k] - d_now, dist + d_lead]
            ids = np.r_[-1, old.nodes[i:k], ids]
        taxi.leg, taxi.node = Leg(pts, ts, dist, ids), path[-1]
        self._set(taxi, state, t, float(ts[-1]))

    def _stop(self, taxi: Taxi, t: float) -> None:
        self._add_distance(taxi, t)
        taxi.leg = None

    # ---- customers -------------------------------------------------------------
    def _request(self, t: float, origin, dest, o_node: int, d_node: int, manual: bool = False) -> Customer:
        self._ids += 1
        c = Customer(self._ids, t, tuple(map(float, origin)), tuple(map(float, dest)), int(o_node), int(d_node), manual)
        self.customers[c.id] = c
        self.waiting.append(c)
        self.requests += 1
        self._event(t, "request", customer=c, manual=manual)
        return c

    def add_customer(self, lat: float, lon: float, dest: tuple[float, float] | None = None,
                     max_snap_m: float = 300) -> Customer:
        """Customer added by the user. Without a destination, one is drawn from real trips that started nearby."""
        roads = self.world.roads
        (o,), (do,) = roads.snap(lat, lon)
        if do > max_snap_m:
            raise ValueError(f"Điểm đón cách đường gần nhất {do:.0f} m (tối đa {max_snap_m:.0f} m)")
        if dest is None:
            tr = self.world.trips
            near = np.argsort((tr.pickup_latitude.to_numpy() - lat) ** 2 + (tr.pickup_longitude.to_numpy() - lon) ** 2)[:200]
            near = [i for i in near if tr.d_node.iloc[i] != o]
            row = tr.iloc[int(self.rng.choice(near))]
            dest, d = (row.dropoff_latitude, row.dropoff_longitude), int(row.d_node)
        else:
            (d,), (dd,) = roads.snap(*dest)
            if dd > max_snap_m:
                raise ValueError(f"Điểm đến cách đường gần nhất {dd:.0f} m (tối đa {max_snap_m:.0f} m)")
            if d == o:
                raise ValueError("Điểm đón và điểm đến trùng nhau")
        return self._request(self.t, (lat, lon), dest, o, d, manual=True)

    def _replay_requests(self, t: float) -> None:
        while self._next < len(self._future_t) and self._future_t[self._next] <= t:
            r = self.world.trips.iloc[self._future_i[self._next]]
            self._request(float(self._future_t[self._next]), (r.pickup_latitude, r.pickup_longitude),
                          (r.dropoff_latitude, r.dropoff_longitude), r.o_node, r.d_node)
            self._next += 1

    def _drop_impatient(self, t: float) -> None:
        limit = self.p.max_wait_min * 60
        for c in [c for c in self.waiting if not c.manual and t - c.t_request > limit]:
            c.t_lost = t
            self.lost += 1
            self.waiting.remove(c)
            self._close(c)
            self._event(t, "lost", customer=c)

    def _close(self, c: Customer) -> None:
        c.to_me = None
        self.customers.pop(c.id, None)
        self._finished.append(c)

    # ---- dispatching ---------------------------------------------------------------
    def _dispatch(self, t: float) -> None:
        """Match waiting customers and vacant taxis with the smallest total pickup time."""
        vacant = [x for x in self.taxis if x.state in (IDLE, REPOSITIONING)]
        if not vacant or not self.waiting:
            return
        f, limit = self._factor(), self.p.max_wait_min * 60
        nodes, lead = map(np.array, zip(*(self._where(x, t) for x in vacant)))
        cost = np.empty((len(self.waiting), len(vacant)))
        for i, c in enumerate(self.waiting):
            if c.to_me is None:
                c.to_me = self.world.roads.times_to(c.o_node)
            eta = lead + c.to_me[0][nodes] * f
            cost[i] = eta - MANUAL_BONUS if c.manual else np.where(t - c.t_request + eta <= limit, eta, FAR)
        matched = set()
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] >= FAR:
                continue
            c, x = self.waiting[i], vacant[j]
            c.t_assigned, c.taxi, x.customer = t, x.id, c
            self._drive(x, TO_PICKUP, t, self.world.roads.path_from_succ(c.to_me[1], int(nodes[j]), c.o_node))
            c.to_me = None
            matched.add(c.id)
            self._event(t, "assigned", x, c, eta_s=round(x.until - t))
        self.waiting = [c for c in self.waiting if c.id not in matched]

    # ---- forecast-driven repositioning ---------------------------------------------------
    def supply(self, t: float, soon_s: float = 900) -> np.ndarray:
        """Taxis per active cell that are vacant, heading there, or dropping off there soon."""
        n = np.zeros(len(self.world.cells))
        for x in self.taxis:
            if x.state in (IDLE, REPOSITIONING, DROPPING) or (x.state == OCCUPIED and x.until - t <= soon_s):
                j = self._cell_pos.get(int(self.node_cell[x.node]))
                if j is not None:
                    n[j] += 1
        return n

    def _reposition(self, t: float) -> None:
        demand = self.world.expected_demand(self.now, self.p.policy)
        supply = self.supply(t)
        if demand.sum() <= 0:
            return
        target = demand / demand.sum() * supply.sum()
        gap = target - supply
        slots = [j for j in np.argsort(-gap) for _ in range(int(np.floor(gap[j] + 0.5))) if gap[j] >= 0.5]
        # surplus taxis: those above the target of their cell, plus any taxi outside the active cells
        spare, movable = np.floor(np.clip(-gap, 0, None) + 0.5), []
        for x in sorted((x for x in self.taxis if x.state == IDLE), key=lambda x: x.since):
            j = self._cell_pos.get(int(self.node_cell[x.node]))
            if j is None or spare[j] >= 1:
                movable.append(x)
                if j is not None:
                    spare[j] -= 1
        if not slots or not movable:
            return
        f = self._factor()
        goals = [int(self.rng.choice(self.world.staging[j])) for j in slots]
        nodes = np.array([x.node for x in movable])
        cost = np.stack([self.world.to_staging(g)[0][nodes] for g in goals]) * f
        cost = np.where(cost <= self.p.reposition_max_min * 60, cost, FAR)
        for i, k in zip(*linear_sum_assignment(cost)):
            x, g = movable[k], goals[i]
            if cost[i, k] >= FAR or x.node == g:
                continue
            cell = int(self.world.cells[slots[i]])
            self._drive(x, REPOSITIONING, t, self.world.roads.path_from_succ(self.world.to_staging(g)[1], x.node, g))
            self._event(t, "reposition", x, cell=cell)

    # ---- taxi state machine -------------------------------------------------------------
    def _advance_taxi(self, x: Taxi, t: float) -> None:
        while x.until <= t:
            u = x.until                 # exact end of the state, independent of the tick
            if x.state == REPOSITIONING:
                self._stop(x, u)
                self._set(x, IDLE, u)
            elif x.state == TO_PICKUP:
                self._stop(x, u)
                x.customer.t_pickup = u
                self.waits.append(u - x.customer.t_request)
                self._set(x, BOARDING, u, u + self.p.boarding_s)
                self._event(u, "pickup", x, x.customer)
            elif x.state == BOARDING:
                c = x.customer
                _, pred = self.world.roads.times_from(c.o_node)
                self._drive(x, OCCUPIED, u, self.world.roads.path_from_pred(pred, c.o_node, c.d_node))
            elif x.state == OCCUPIED:
                self._stop(x, u)
                x.occupied_s += u - x.since
                x.customer.t_dropoff = u
                self._set(x, DROPPING, u, u + self.p.dropoff_s)
            elif x.state == DROPPING:
                c, x.customer = x.customer, None
                x.trips += 1
                self.served += 1
                self._close(c)
                self._set(x, IDLE, u)
                self._event(u, "dropoff", x, c)         # the taxi signals that it is free again

    # ---- public API ------------------------------------------------------------------------
    def step(self) -> None:
        t = min(self.t + TICK_S, self.t_end)
        self.t = t
        for x in self.taxis:
            if x.until <= t:
                self._advance_taxi(x, t)
        if t >= self.t_end:
            return
        self._replay_requests(t)
        self._drop_impatient(t)
        if t % self.p.dispatch_every_s == 0:
            self._dispatch(t)
        if self.p.policy != "none" and t % self.p.reposition_every_s == TICK_S:
            self._reposition(t)

    def run(self, seconds: float) -> None:
        end = min(self.t + seconds, self.t_end)
        while self.t < end:
            self.step()

    def advance(self, seconds: float, track: int | None = None, animate: bool = True) -> dict[str, Any]:
        """Run and return what a client needs to animate this interval.

        Positions are given for every tick, or only for the last one when ``animate`` is False.
        """
        t0, times, pos, states = self.t, [], [], []
        end = min(self.t + seconds, self.t_end)
        while self.t < end:
            self.step()
            if not animate and self.t < end:
                continue
            times.append(self.t)
            pos.append([self.position(x, self.t) for x in self.taxis])
            states.append([x.state for x in self.taxis])
        out = {"t0": t0, "t1": self.t, "now": str(self.now), "done": self.t >= self.t_end, "times": times,
                "pos": np.round(np.array(pos).reshape(len(times), len(self.taxis), 2), 5).tolist(), "state": states,
                **self.snapshot(track)}
        self.events, self._finished = [], []        # delivered; signals raised between calls go to the next one
        return out

    def snapshot(self, track: int | None = None) -> dict[str, Any]:
        return {"customers": [c.as_dict() for c in (*self.customers.values(), *self._finished)],
                "events": sorted(self.events, key=lambda e: e["t"]), "stats": self.stats(),
                "track": self.describe(track) if track is not None and 0 <= track < len(self.taxis) else None}

    def describe(self, taxi_id: int) -> dict[str, Any]:
        """One taxi, with its current route as [lat, lon, time] points."""
        x = self.taxis[taxi_id]
        route, (empty, occupied) = [], self._distances(x, self.t)
        if x.leg is not None:
            route = [[round(a, 5), round(b, 5), round(t, 1)] for (a, b), t in zip(x.leg.pts.tolist(), x.leg.t.tolist())]
        return {"taxi": x.id, "state": STATES[x.state], "customer": x.customer and x.customer.id, "route": route,
                "eta_s": None if np.isinf(x.until) else round(x.until - self.t), "trips": x.trips,
                "empty_km": round(empty / 1000, 1), "occupied_km": round(occupied / 1000, 1)}

    def stats(self) -> dict[str, Any]:
        n = len(self.taxis)
        count = np.bincount([x.state for x in self.taxis], minlength=len(STATES))
        empty, occ = np.sum([self._distances(x, self.t) for x in self.taxis], axis=0).tolist()
        busy = sum(x.occupied_s + (self.t - x.since if x.state == OCCUPIED else 0) for x in self.taxis)
        closed = self.served + self.lost
        return {"requests": self.requests, "served": self.served, "lost": self.lost, "waiting": len(self.waiting),
                "service_rate": round(self.served / closed, 4) if closed else None,
                "avg_wait_s": round(float(np.mean(self.waits)), 1) if self.waits else None,
                "p90_wait_s": round(float(np.quantile(self.waits, 0.9)), 1) if self.waits else None,
                "utilisation": round(busy / (n * self.t), 4) if self.t else None,
                "empty_km": round(empty / 1000, 1), "occupied_km": round(occ / 1000, 1),
                "fleet": {s: int(k) for s, k in zip(STATES, count)}}
