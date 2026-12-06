import numpy as np
import pandas as pd
import pytest

from taxi_demand.config import load_config
from taxi_demand.data.aggregate import build_demand_tensor, slot_timestamps
from taxi_demand.data.clean import clean_trips, haversine_m
from taxi_demand.data.grid import Grid
from taxi_demand.data.split import split_slots

CFG = load_config()
GRID = Grid(40.0, 41.0, -74.0, -73.0, rows=2, cols=4)


def test_haversine_known_distance():
    # ~1 degree of latitude ~ 111.2 km
    assert haversine_m(40.0, -74.0, 41.0, -74.0) == pytest.approx(111_195, rel=1e-3)


def test_grid_assign_rows_cols_and_outside():
    row, col, cell = GRID.assign([40.1, 40.9, 39.0, 40.5], [-73.9, -73.1, -73.5, -73.6])
    assert list(row) == [0, 1, -1, 1]
    assert list(col) == [0, 3, -1, 1]
    assert list(cell) == [0, 7, -1, 5]


def test_grid_neighbours_are_geographic_neighbours():
    cells = {c["cell"]: c for c in GRID.cells()}
    a, b = cells[GRID.cell_id(0, 0)], cells[GRID.cell_id(0, 1)]
    assert a["lon_max"] == pytest.approx(b["lon_min"])
    assert a["lat_min"] == pytest.approx(b["lat_min"])


def _trips(times_p, times_d, cells_p, cells_d):
    return pd.DataFrame({
        "pickup_datetime": pd.to_datetime(times_p), "dropoff_datetime": pd.to_datetime(times_d),
        "pickup_cell": cells_p, "dropoff_cell": cells_d,
    })


def test_tensor_counts_and_sum():
    ts = slot_timestamps("2016-01-01", "2016-01-01 02:00", "30min")
    trips = _trips(
        ["2016-01-01 00:10", "2016-01-01 00:20", "2016-01-01 01:45", "2016-01-01 00:05"],
        ["2016-01-01 00:40", "2016-01-01 00:50", "2016-01-01 02:30", "2016-01-01 00:15"],
        [0, 0, 7, -1], [1, 1, 2, 3],
    )
    t = build_demand_tensor(trips, GRID, ts, 30)
    assert t.shape == (4, 2, 2, 4)
    assert t[0, 0, 0, 0] == 2           # two pickups in cell 0, slot 0
    assert t[3, 0, 1, 3] == 1           # cell 7 = row 1 col 3, slot 3 (01:30-02:00)
    assert t[:, 0].sum() == 3           # outside-grid pickup excluded
    assert t[1, 1, 0, 1] == 2           # dropoffs in cell 1 at slot 1
    assert t[:, 1].sum() == 3           # dropoff at 02:30 is outside the time range


def test_split_is_chronological_and_disjoint():
    ts = slot_timestamps("2016-01-01", "2016-07-01", "30min")
    s = split_slots(ts, "2016-05-01", "2016-06-01")
    assert s["train"].max() < s["val"].min() < s["val"].max() < s["test"].min()
    assert len(s["train"]) + len(s["val"]) + len(s["test"]) == len(ts)
    assert ts[s["test"][0]] == pd.Timestamp("2016-06-01")


def test_clean_rules_remove_bad_rows():
    good = dict(pickup_latitude=40.75, pickup_longitude=-73.98, dropoff_latitude=40.76, dropoff_longitude=-73.97,
                trip_duration=600, passenger_count=1)
    rows = [good] * 200 + [
        {**good, "pickup_latitude": 0.0},          # zero gps
        {**good, "trip_duration": 10},             # too short
        {**good, "passenger_count": 0},            # no passenger
        {**good, "dropoff_latitude": 40.75, "dropoff_longitude": -73.98},  # 0 m trip
    ]
    df, report = clean_trips(pd.DataFrame(rows), CFG["cleaning"])
    assert len(df) == 200
    assert report["removed_total"] == 4
    assert {"distance_m", "speed_kmh"} <= set(df.columns)


def test_processed_data_if_available():
    path = CFG.processed_dir / "demand.npz"
    if not path.exists():
        pytest.skip("run scripts/prepare_data.py first")
    from taxi_demand.data.processed import load_processed

    d = load_processed(CFG)
    assert d.tensor.ndim == 4 and d.tensor.shape[1] == 2
    assert (d.tensor >= 0).all()
    hourly = pd.Series(d.pickups.sum(axis=(1, 2)), index=d.timestamps).groupby(lambda t: t.hour).sum()
    assert hourly.idxmin() in (3, 4, 5), "timestamps must stay NYC local time (minimum at night)"
    assert hourly.idxmax() in (18, 19, 20)
