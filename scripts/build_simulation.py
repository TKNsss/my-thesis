"""Build the inputs of the taxi simulator into artifacts/app/simulation/.

1. roads.npz       road graph from OpenStreetMap (downloaded once to data/raw/osm/)
2. trips.parquet   real June 2016 trips inside the grid, replayed as customers
3. congestion.json travel-time factor by day type and hour, calibrated on Jan-Apr trips only
4. staging.npz     typical pickup intersections of each active cell (Jan-Apr), where repositioned taxis wait

Usage:  python scripts/build_simulation.py      (after prepare_data.py)
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from taxi_demand.config import Config, load_config
from taxi_demand.data.processed import load_processed
from taxi_demand.simulation.roads import RoadNetwork

OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
ROAD_TYPES = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street"
MARGIN = 0.005                  # degrees of road kept around the grid
MAX_SNAP_M = 250
STAGING_PER_CELL = 15


def download_roads(cfg: Config) -> list[dict]:
    path = cfg.raw_csv.parent / "osm" / "roads_manhattan.json"
    if not path.exists():
        g = cfg["grid"]
        box = (g["lat_min"] - MARGIN, g["lon_min"] - MARGIN, g["lat_max"] + MARGIN, g["lon_max"] + MARGIN)
        query = (f'[out:json][timeout:120];way["highway"~"^({ROAD_TYPES})(_link)?$"]'
                 f'({",".join(f"{b:.4f}" for b in box)});out body;>;out skel qt;')
        body = urllib.parse.urlencode({"data": query}).encode()
        for attempt in range(6):
            url = OVERPASS[attempt % len(OVERPASS)]
            try:
                print(f"downloading roads from {url}")
                req = urllib.request.Request(url, body, {"User-Agent": "road-graph-builder/1.0"})
                with urllib.request.urlopen(req, timeout=150) as r:
                    raw = r.read()
                if len(json.loads(raw)["elements"]) < 1000:
                    raise ValueError("incomplete response")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                break
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as e:
                print(f"  failed: {e}")
                time.sleep(5)
        else:
            raise SystemExit("no Overpass server answered - try again later")
    return json.loads(path.read_text(encoding="utf-8"))["elements"]


def snap_trips(trips: pd.DataFrame, roads: RoadNetwork) -> pd.DataFrame:
    trips = trips[(trips.pickup_cell >= 0) & (trips.dropoff_cell >= 0)].copy()
    o, do = roads.snap(trips.pickup_latitude, trips.pickup_longitude)
    d, dd = roads.snap(trips.dropoff_latitude, trips.dropoff_longitude)
    trips["o_node"], trips["d_node"] = o, d
    return trips[(do <= MAX_SNAP_M) & (dd <= MAX_SNAP_M) & (o != d)]


def calibrate(trips: pd.DataFrame, roads: RoadNetwork, seed: int, per_hour: int = 400) -> tuple[dict, pd.DataFrame]:
    """Median (real duration / free-flow duration) by weekday-weekend and hour."""
    t = trips.assign(hour=trips.pickup_datetime.dt.hour, weekend=trips.pickup_datetime.dt.day_of_week >= 5)
    t = t.sample(frac=1, random_state=seed).groupby(["weekend", "hour"]).head(per_hour).copy()
    t["free_s"] = [roads.times_from(o)[0][d] for o, d in zip(t.o_node, t.d_node)]
    t = t[t.free_s >= 60]
    t["ratio"] = t.trip_duration / t.free_s
    med = t.groupby(["weekend", "hour"]).ratio.median()
    return {"weekday": med[False].round(3).tolist(), "weekend": med[True].round(3).tolist()}, t


def main() -> None:
    cfg = load_config()
    out = cfg.artifacts_dir / "app" / "simulation"
    out.mkdir(parents=True, exist_ok=True)

    roads = RoadNetwork.from_osm(download_roads(cfg))
    roads.save(out / "roads.npz")
    print(f"roads: {roads.n_nodes} intersections, {len(roads.u)} directed edges, "
          f"{roads.length_m.sum() / 1000:.0f} km of lanes")

    cols = ["pickup_datetime", "dropoff_datetime", "trip_duration", "pickup_latitude", "pickup_longitude",
            "dropoff_latitude", "dropoff_longitude", "pickup_cell", "dropoff_cell"]
    trips = pd.read_parquet(cfg.interim_dir / "trips_clean.parquet", columns=cols)
    train = trips[trips.pickup_datetime < cfg["split"]["train_end"]].sample(60_000, random_state=cfg.seed)
    train = snap_trips(train, roads)
    factors, sample = calibrate(train, roads, cfg.seed)
    cells = load_processed(cfg).active_cells
    rng = np.random.default_rng(cfg.seed)
    nodes = np.stack([rng.choice(train.o_node[train.pickup_cell == c].to_numpy(), STAGING_PER_CELL) for c in cells])
    np.savez_compressed(out / "staging.npz", cells=cells, nodes=nodes)

    # a few hours of May are kept so that the fleet can be placed at the start of June
    test = trips[trips.pickup_datetime >= pd.Timestamp(cfg["split"]["val_end"]) - pd.Timedelta(hours=6)]
    june = snap_trips(test, roads).sort_values("pickup_datetime")
    june.to_parquet(out / "trips.parquet", index=False)
    print(f"customers: {len(june)} of {len(test)} trips start and end inside the grid ({len(june) / len(test):.1%})")

    # check the calibration on the unseen test month
    chk = june.sample(4000, random_state=cfg.seed)
    hour, weekend = chk.pickup_datetime.dt.hour, chk.pickup_datetime.dt.day_of_week >= 5
    f = np.where(weekend, np.array(factors["weekend"])[hour], np.array(factors["weekday"])[hour])
    est = f * np.array([roads.times_from(o)[0][d] for o, d in zip(chk.o_node, chk.d_node)])
    factors["check_june"] = {"median_real_s": float(chk.trip_duration.median()), "median_simulated_s": round(float(np.median(est)), 1),
                             "median_ape_pct": round(float((np.abs(est - chk.trip_duration) / chk.trip_duration).median() * 100), 1),
                             "n_calibration": len(sample)}
    (out / "congestion.json").write_text(json.dumps(factors, indent=2))
    print("congestion weekday:", factors["weekday"])
    print("check on June trips:", factors["check_june"])


if __name__ == "__main__":
    main()
