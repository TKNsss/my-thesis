import numpy as np
import pandas as pd
import pytest

from taxi_demand.data.grid import Grid
from taxi_demand.data.processed import DemandData
from taxi_demand.evaluation.metrics import compute_metrics
from taxi_demand.evaluation.protocol import WEEK, split_origins, targets
from taxi_demand.features.tabular import FeatureContext, TabularBuilder, neighbour_mean
from taxi_demand.models import baselines

H = 4


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    ts = pd.date_range("2016-01-01", periods=48 * 7 * 6, freq="30min")
    tensor = rng.poisson(3, size=(len(ts), 2, 3, 3)).astype(np.int32)
    idx = np.arange(len(ts))
    n_tr, n_va = 48 * 7 * 4, 48 * 7
    splits = {"train": idx[:n_tr], "val": idx[n_tr:n_tr + n_va], "test": idx[n_tr + n_va:]}
    active = np.ones((3, 3), bool)
    active[0, 0] = False
    return DemandData(tensor, ts, splits, active, Grid(40.0, 40.3, -74.0, -73.7, 3, 3))


def test_metrics_known_values():
    m = compute_metrics([0, 10, 20], [1, 10, 18], mape_min_actual=5)
    assert m["MAE"] == pytest.approx(1.0)
    assert m["RMSE"] == pytest.approx(np.sqrt(5 / 3))
    assert m["WAPE"] == pytest.approx(100 * 3 / 30)
    assert m["MAPE"] == pytest.approx(100 * (0 + 0.1) / 2)   # y=0 excluded


def test_origins_targets_inside_split(toy):
    o = split_origins(toy, "test", H)
    test = toy.splits["test"]
    assert o[0] == test[0] - 1 and o[-1] + H == test[-1]
    tr = split_origins(toy, "train", H)
    assert tr.min() >= WEEK and tr.max() + H <= toy.splits["train"][-1]


def test_baselines_shapes_and_naive(toy):
    o, cells = split_origins(toy, "val", H), toy.active_cells
    y_naive = baselines.naive(toy, o, H, cells)
    assert y_naive.shape == (len(o), H, len(cells))
    flat = toy.pickups.reshape(len(toy.pickups), -1)
    assert np.allclose(y_naive[:, 2], flat[o][:, cells])
    sw = baselines.seasonal_naive(toy, o, H, cells, WEEK)
    assert np.allclose(sw[:, 0], flat[o + 1 - WEEK][:, cells])


def test_neighbour_mean_corner():
    x = np.arange(9, dtype=np.float32).reshape(1, 3, 3)
    nb = neighbour_mean(x)
    assert nb[0, 0, 0] == pytest.approx((1 + 3 + 4) / 3)
    assert nb[0, 1, 1] == pytest.approx((0 + 1 + 2 + 3 + 5 + 6 + 7 + 8) / 8)


def test_tabular_has_no_future_leakage(toy):
    """Changing demand AFTER the origin must not change the features (only the target)."""
    ctx = FeatureContext.build(toy, 48, [], None)
    o = split_origins(toy, "val", H)[:50]
    X1, y1 = TabularBuilder(toy, ctx).build(o, 2)
    future = toy.tensor.copy()
    future[o.max() + 1:] += 100
    toy2 = DemandData(future, toy.timestamps, toy.splits, toy.active, toy.grid)
    X2, y2 = TabularBuilder(toy2, ctx).build(o, 2)
    pd.testing.assert_frame_equal(X1, X2)
    assert len(X1) == len(o) * len(toy.active_cells)
    assert not np.allclose(y1, y2)


def test_targets_shape(toy):
    o, cells = split_origins(toy, "test", H), toy.active_cells
    assert targets(toy, o, H, cells).shape == (len(o), H, len(cells))


def test_diebold_mariano_detects_only_real_differences():
    from taxi_demand.evaluation.evaluate import diebold_mariano
    rng = np.random.default_rng(0)
    a = np.abs(rng.normal(size=(1000, 4, 10)))
    _, _, p_same = diebold_mariano(a, np.abs(rng.normal(size=a.shape)))
    diff, stat, p_diff = diebold_mariano(a, 0.9 * a)
    assert p_same > 0.05
    assert diff > 0 and stat > 0 and p_diff < 1e-6
