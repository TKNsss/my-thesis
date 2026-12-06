"""KMeans hotspot analysis of pickup locations (port of the old ``run_kmeans_grid``).

In the new design KMeans clusters are an *analysis* tool (where are the demand
hotspots?) and a feature for XGBoost (cluster id of each grid cell). They are no
longer the forecasting unit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

KM_PER_DEG_LAT = 111.0
KM_PER_DEG_LON = 84.3   # cos(40.75 deg) * 111


def _to_km(lat, lon) -> np.ndarray:
    """Equirectangular projection to km so KMeans distances are isotropic."""
    return np.column_stack([np.asarray(lat) * KM_PER_DEG_LAT, np.asarray(lon) * KM_PER_DEG_LON])


def kmeans_grid_search(lat, lon, k_values=(8, 12, 16, 20, 25, 30), sample_size=200_000,
                       score_sample=20_000, seed=42) -> tuple[pd.DataFrame, dict[int, KMeans]]:
    rng = np.random.default_rng(seed)
    X = _to_km(lat, lon)
    if len(X) > sample_size:
        X = X[rng.choice(len(X), sample_size, replace=False)]
    score_idx = rng.choice(len(X), min(score_sample, len(X)), replace=False)

    rows, models = [], {}
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        labels = km.labels_
        sizes = np.bincount(labels, minlength=k)
        d = cdist(km.cluster_centers_, km.cluster_centers_)
        np.fill_diagonal(d, np.inf)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X[score_idx], labels[score_idx]),
            "davies_bouldin": davies_bouldin_score(X[score_idx], labels[score_idx]),
            "size_min": int(sizes.min()), "size_max": int(sizes.max()),
            "min_center_dist_km": float(d.min()),
        })
        models[k] = km
    return pd.DataFrame(rows), models


def choose_k(summary: pd.DataFrame, min_center_dist_km: float = 1.0) -> int:
    """Best silhouette among runs whose closest centres are at least ``min_center_dist_km`` apart."""
    ok = summary[summary.min_center_dist_km >= min_center_dist_km]
    return int((ok if len(ok) else summary).sort_values("silhouette", ascending=False).iloc[0]["k"])


def cluster_centers(km: KMeans, lat, lon) -> pd.DataFrame:
    labels = km.predict(_to_km(lat, lon))
    c = km.cluster_centers_
    out = pd.DataFrame({"cluster": np.arange(len(c)), "lat": c[:, 0] / KM_PER_DEG_LAT, "lon": c[:, 1] / KM_PER_DEG_LON})
    out["pickups"] = np.bincount(labels, minlength=len(c))
    out["share_pct"] = 100 * out.pickups / out.pickups.sum()
    return out.sort_values("pickups", ascending=False).reset_index(drop=True)


def assign_cells_to_clusters(km: KMeans, cells: list[dict]) -> dict[int, int]:
    """Cluster id of each grid cell centroid (used as an XGBoost feature)."""
    lab = km.predict(_to_km([c["lat"] for c in cells], [c["lon"] for c in cells]))
    return {int(c["cell"]): int(l) for c, l in zip(cells, lab)}
