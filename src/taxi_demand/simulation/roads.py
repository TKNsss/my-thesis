"""Directed road network of Manhattan built from OpenStreetMap.

Nodes are intersections and ends of OSM ways (other points are folded into edge geometry), edge
weights are free-flow travel times in seconds. One-way streets are respected and only the largest
strongly connected component is kept, so every node can be reached from every other node.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

M_PER_DEG_LAT = 111_320.0

# Assumed free-flow speed (km/h) by OSM road class. Only the ratios between classes matter:
# the absolute level is calibrated on real trip durations (see build_simulation.py).
SPEED_KMH = {"motorway": 70, "trunk": 60, "primary": 40, "secondary": 40, "tertiary": 35,
             "unclassified": 30, "residential": 30, "living_street": 15}


@dataclass
class RoadNetwork:
    lat: np.ndarray            # (N,) intersections
    lon: np.ndarray
    u: np.ndarray              # (E,) edge start / end node
    v: np.ndarray
    time_s: np.ndarray         # (E,) free-flow travel time
    length_m: np.ndarray       # (E,)
    geom_ptr: np.ndarray       # (E+1,) offsets into geom: polyline of edge e = geom[ptr[e]:ptr[e+1]]
    geom: np.ndarray           # (G, 2) lat, lon (includes both end nodes)
    _edge: dict[tuple[int, int], int] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        n = len(self.lat)
        self._edge = {(int(a), int(b)): e for e, (a, b) in enumerate(zip(self.u, self.v))}
        self._graph = csr_matrix((self.time_s, (self.u, self.v)), shape=(n, n))
        self._reverse = self._graph.T.tocsr()
        self._kx = M_PER_DEG_LAT * np.cos(np.radians(float(np.mean(self.lat))))
        # share of the edge already driven at each geometry point
        seg = np.r_[0.0, np.hypot(np.diff(self.geom[:, 0]) * M_PER_DEG_LAT, np.diff(self.geom[:, 1]) * self._kx)]
        seg[self.geom_ptr[:-1]] = 0
        cum = np.cumsum(seg)
        start, end = cum[self.geom_ptr[:-1]], cum[self.geom_ptr[1:] - 1]
        edge_of = np.repeat(np.arange(len(self.u)), np.diff(self.geom_ptr))
        self._frac = (cum - start[edge_of]) / (end - start)[edge_of]
        self._tree = cKDTree(np.c_[self.lat * M_PER_DEG_LAT, self.lon * self._kx])

    @property
    def n_nodes(self) -> int:
        return len(self.lat)

    # ---- geometry ------------------------------------------------------------
    def snap(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        """Nearest intersection and its distance in metres."""
        d, i = self._tree.query(np.c_[np.atleast_1d(lat) * M_PER_DEG_LAT, np.atleast_1d(lon) * self._kx])
        return i, d

    # ---- routing (free-flow seconds) ------------------------------------------
    def times_from(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        """(time, predecessor) from ``node`` to every node."""
        return dijkstra(self._graph, indices=int(node), return_predecessors=True)

    def times_to(self, node: int) -> tuple[np.ndarray, np.ndarray]:
        """(time, successor) from every node to ``node``."""
        return dijkstra(self._reverse, indices=int(node), return_predecessors=True)

    @staticmethod
    def path_from_pred(pred: np.ndarray, source: int, target: int) -> list[int]:
        path = [int(target)]
        while path[-1] != source:
            path.append(int(pred[path[-1]]))
        return path[::-1]

    @staticmethod
    def path_from_succ(succ: np.ndarray, source: int, target: int) -> list[int]:
        path = [int(source)]
        while path[-1] != target:
            path.append(int(succ[path[-1]]))
        return path

    def polyline(self, nodes: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Geometry of a node path: points (P, 2), free-flow time and metres at each point, node index per point (-1 = none)."""
        edges = [self._edge[ab] for ab in zip(nodes, nodes[1:])]
        if not edges:
            n = nodes[0]
            return np.array([[self.lat[n], self.lon[n]]]), np.zeros(1), np.zeros(1), np.array([n])
        # points of all edges, without the first point of every edge but the first one
        n_pts = self.geom_ptr[np.array(edges) + 1] - self.geom_ptr[edges] - 1
        idx = np.concatenate([np.arange(self.geom_ptr[e] + 1, self.geom_ptr[e + 1]) for e in edges])
        before = lambda w: np.repeat(np.r_[0.0, np.cumsum(w[edges])[:-1]], n_pts)
        times = self._frac[idx] * np.repeat(self.time_s[edges], n_pts) + before(self.time_s)
        dist = self._frac[idx] * np.repeat(self.length_m[edges], n_pts) + before(self.length_m)
        ids = np.full(len(idx), -1)
        ids[np.cumsum(n_pts) - 1] = nodes[1:]
        first = self.geom[self.geom_ptr[edges[0]]]
        return np.vstack([first, self.geom[idx]]), np.r_[0.0, times], np.r_[0.0, dist], np.r_[nodes[0], ids]

    # ---- io --------------------------------------------------------------------
    FIELDS = ("lat", "lon", "u", "v", "time_s", "length_m", "geom_ptr", "geom")

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.FIELDS})

    @classmethod
    def load(cls, path: Path) -> "RoadNetwork":
        z = np.load(path)
        return cls(**{k: z[k] for k in cls.FIELDS})

    # ---- construction ------------------------------------------------------------
    @classmethod
    def from_osm(cls, elements: list[dict[str, Any]]) -> "RoadNetwork":
        coords = {e["id"]: (e["lat"], e["lon"]) for e in elements if e["type"] == "node"}
        directed: list[tuple[list[int], float]] = []
        neighbours: dict[int, set[int]] = defaultdict(set)
        ends: set[int] = set()
        for w in elements:
            if w["type"] != "way":
                continue
            tags = w.get("tags", {})
            if tags.get("access") in ("no", "private") or tags.get("motor_vehicle") in ("no", "private"):
                continue
            nodes = [n for n in w["nodes"] if n in coords]
            if len(nodes) < 2:
                continue
            kind = tags["highway"].removesuffix("_link")
            speed = SPEED_KMH.get(kind, 30) / 3.6
            oneway = tags.get("oneway")
            if oneway is None and (kind == "motorway" or tags.get("junction") == "roundabout"):
                oneway = "yes"
            if oneway == "-1":
                nodes, oneway = nodes[::-1], "yes"
            directed.append((nodes, speed))
            if oneway not in ("yes", "true", "1"):
                directed.append((nodes[::-1], speed))
            ends.update((nodes[0], nodes[-1]))
            for a, b in zip(nodes, nodes[1:]):
                neighbours[a].add(b)
                neighbours[b].add(a)
        # keep way ends and crossings as graph nodes; everything else is geometry
        keep = ends | {n for n, nb in neighbours.items() if len(nb) != 2}

        kx = M_PER_DEG_LAT * np.cos(np.radians(np.mean([c[0] for c in coords.values()])))
        edges: dict[tuple[int, int], tuple[float, float, list]] = {}
        for nodes, speed in directed:
            start = 0
            for i in range(1, len(nodes)):
                if nodes[i] not in keep:
                    continue
                g = np.array([coords[n] for n in nodes[start:i + 1]])
                a, b, start = nodes[start], nodes[i], i
                length = float(np.hypot(np.diff(g[:, 0]) * M_PER_DEG_LAT, np.diff(g[:, 1]) * kx).sum())
                if a == b or length <= 0:
                    continue
                if (a, b) not in edges or length / speed < edges[(a, b)][0]:
                    edges[(a, b)] = (length / speed, length, g.tolist())

        ids = sorted({n for e in edges for n in e})
        pos = {n: i for i, n in enumerate(ids)}
        uv = np.array([(pos[a], pos[b]) for a, b in edges])
        _, comp = connected_components(csr_matrix((np.ones(len(uv)), (uv[:, 0], uv[:, 1])), shape=(len(ids),) * 2),
                                       directed=True, connection="strong")
        main = comp == np.bincount(comp).argmax()
        new = np.cumsum(main) - 1
        rows = [(new[p], new[q], *e) for (p, q), e in zip(uv, edges.values()) if main[p] and main[q]]
        xy = np.array([coords[n] for n, m in zip(ids, main) if m])
        return cls(lat=xy[:, 0], lon=xy[:, 1],
                   u=np.array([r[0] for r in rows], dtype=np.int32), v=np.array([r[1] for r in rows], dtype=np.int32),
                   time_s=np.array([r[2] for r in rows]), length_m=np.array([r[3] for r in rows]),
                   geom_ptr=np.cumsum([0] + [len(r[4]) for r in rows]),
                   geom=np.concatenate([np.array(r[4]) for r in rows]))
