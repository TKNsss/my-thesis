"""Does forecast-driven repositioning help? Compare policies on the same customers, day by day.

For every day, fleet size and policy, one full day (00:00-24:00) is simulated. Within a day all policies
see the same customers and the same starting positions, so differences are paired.

Outputs:  artifacts/metrics/simulation_daily.csv      one row per run
          artifacts/metrics/simulation_policies.csv   daily averages per fleet size and policy (shown in the app)
          artifacts/metrics/simulation_paired.csv     paired differences with 95% confidence intervals

Usage:  python scripts/run_simulation.py [--first 2016-06-06] [--days 14] [--fleets 100 120 160] [--workers 8]
"""
from __future__ import annotations

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from taxi_demand.config import load_config
from taxi_demand.simulation import SimParams, Simulation, World
from taxi_demand.simulation.world import ORACLE

CFG = load_config()
POLICIES = ["none", "hist_avg", "xgboost", "cnn_lstm", "hybrid_residual", ORACLE]
PAIRS = [("hist_avg", "none"), ("hybrid_residual", "none"), ("hybrid_residual", "hist_avg"),
         ("hybrid_residual", "xgboost"), ("hybrid_residual", "cnn_lstm"), (ORACLE, "hybrid_residual")]
METRICS = ["service_rate", "lost", "avg_wait_s", "utilisation", "empty_km", "occupied_km"]
_world: World | None = None


def run_day(job: tuple[str, int, str]) -> dict:
    global _world
    _world = _world or World.load(CFG)
    day, fleet, policy = job
    sim = Simulation(_world, day, SimParams(**{**CFG["simulation"], "fleet_size": fleet, "policy": policy, "duration_h": 24}))
    sim.run(24 * 3600)
    st = sim.stats()
    return {"day": day, "fleet_size": fleet, "policy": policy, **{k: st[k] for k in ("requests", "served", *METRICS)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="2016-06-06")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--fleets", type=int, nargs="+", default=[100, 120, 160])
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()

    days = [str(d.date()) for d in pd.date_range(a.first, periods=a.days)]
    jobs = list(itertools.product(days, a.fleets, POLICIES))
    print(f"{len(jobs)} simulated days on {a.workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i, r in enumerate(pool.map(run_day, jobs), 1):
            rows.append(r)
            if i % 18 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(CFG.artifact("metrics", "simulation_daily.csv"), index=False)

    summary = df.groupby(["fleet_size", "policy"])[["requests", "served", *METRICS]].mean().round(4).reset_index()
    summary["order"] = summary.policy.map(POLICIES.index)
    summary = summary.sort_values(["fleet_size", "order"]).drop(columns="order")
    summary = summary.assign(days=len(days), first_day=days[0], last_day=days[-1])
    summary.to_csv(CFG.artifact("metrics", "simulation_policies.csv"), index=False)

    paired = []
    for fleet, g in df.groupby("fleet_size"):
        for m in ("service_rate", "avg_wait_s", "empty_km"):
            w = g.pivot(index="day", columns="policy", values=m)
            for p, q in PAIRS:
                d = w[p] - w[q]
                half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                paired.append({"fleet_size": fleet, "metric": m, "policy": p, "versus": q, "diff": round(d.mean(), 5),
                               "ci_low": round(d.mean() - half, 5), "ci_high": round(d.mean() + half, 5),
                               "significant": bool(abs(d.mean()) > half)})
    paired = pd.DataFrame(paired)
    paired.to_csv(CFG.artifact("metrics", "simulation_paired.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 100):
        print(summary.to_string(index=False), "\n")
        print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
