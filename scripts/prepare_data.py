"""Raw CSV -> cleaned trips -> grid cells -> demand tensor + splits.

Usage:  python scripts/prepare_data.py
"""
from __future__ import annotations

import json
import time

import numpy as np

from taxi_demand.config import load_config
from taxi_demand.data.aggregate import build_demand_tensor, slot_timestamps
from taxi_demand.data.clean import clean_trips
from taxi_demand.data.grid import Grid
from taxi_demand.data.load import load_raw
from taxi_demand.data.processed import DemandData, save_processed
from taxi_demand.data.split import split_slots


def main() -> None:
    cfg = load_config()
    t0 = time.time()

    print(f"[1/4] Loading {cfg.raw_csv} ...")
    raw = load_raw(cfg.raw_csv)
    print(f"      {len(raw):,} raw trips, {raw.pickup_datetime.min()} -> {raw.pickup_datetime.max()}")

    print("[2/4] Cleaning ...")
    trips, report = clean_trips(raw, cfg["cleaning"])
    for s in report["steps"]:
        print(f"      {s['rule']:<18} removed {s['removed']:>7,}  remaining {s['remaining']:>9,}")

    print("[3/4] Assigning grid cells ...")
    grid = Grid.from_config(cfg["grid"])
    for p in ("pickup", "dropoff"):
        r, c, cell = grid.assign(trips[f"{p}_latitude"], trips[f"{p}_longitude"])
        trips[f"{p}_row"], trips[f"{p}_col"], trips[f"{p}_cell"] = r.astype("int16"), c.astype("int16"), cell.astype("int16")
    in_grid = int((trips.pickup_cell >= 0).sum())
    report["pickups_in_grid"] = in_grid
    report["pickups_in_grid_pct"] = round(100 * in_grid / len(trips), 2)
    print(f"      pickups inside grid: {in_grid:,} ({report['pickups_in_grid_pct']}%)")

    cfg.interim_dir.mkdir(parents=True, exist_ok=True)
    trips.to_parquet(cfg.interim_dir / "trips_clean.parquet", index=False)

    print("[4/4] Building demand tensor ...")
    tcfg = cfg["time"]
    timestamps = slot_timestamps(tcfg["start"], tcfg["end"], cfg.slot_freq)
    tensor = build_demand_tensor(trips, grid, timestamps, int(tcfg["slot_minutes"]))
    assert tensor[:, 0].sum() == in_grid, "pickup tensor sum must equal pickups inside the grid"

    splits = split_slots(timestamps, cfg["split"]["train_end"], cfg["split"]["val_end"])
    train_mean = tensor[splits["train"], 0].mean(axis=0)              # (H, W)
    active = train_mean >= float(cfg["grid"]["active_min_mean"])

    data = DemandData(tensor=tensor, timestamps=timestamps, splits=splits, active=active, grid=grid)
    props = {
        int(grid.cell_id(r, c)): {"active": bool(active[r, c]), "train_mean": round(float(train_mean[r, c]), 4)}
        for r in range(grid.rows) for c in range(grid.cols)
    }
    grid_meta = {
        "grid": cfg["grid"],
        "slot_minutes": int(tcfg["slot_minutes"]),
        "n_slots": len(timestamps),
        "splits": {k: [str(timestamps[v[0]]), str(timestamps[v[-1]]), int(len(v))] for k, v in splits.items()},
        "n_active": int(active.sum()),
        "active_share_of_pickups": round(float(tensor[:, 0][:, active].sum() / tensor[:, 0].sum()), 4),
        "geojson": grid.geojson(props),
    }
    save_processed(cfg.processed_dir, data, grid_meta)
    report["n_active_cells"] = int(active.sum())
    report["active_share_of_pickups"] = grid_meta["active_share_of_pickups"]
    with open(cfg.processed_dir / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"      tensor {tensor.shape}, active cells {int(active.sum())}/{grid.n_cells} "
          f"({100 * grid_meta['active_share_of_pickups']:.1f}% of grid pickups)")
    for k, v in grid_meta["splits"].items():
        print(f"      {k:<5} {v[0]} -> {v[1]}  ({v[2]} slots)")
    print(f"Done in {time.time() - t0:.1f}s -> {cfg.processed_dir}")


if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    main()
