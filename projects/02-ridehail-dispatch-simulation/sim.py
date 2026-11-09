"""
Ride-hailing dispatch simulation: greedy nearest-driver vs. batched optimal matching.

Setting (synthetic, all assumptions are explicit and adjustable):
- A 10 km x 10 km grid city; distances are Manhattan (L1); driver speed 30 km/h.
- Riders arrive as a Poisson process whose rate varies over time; 60% of pickups come from
  4 hotspots, 40% are uniform. Dropoffs are uniform. Riders cancel if not picked up in time.
- Drivers become idle at the dropoff location of their last trip.

Policies:
- greedy:  every step, riders are served first-come-first-served by the nearest idle driver.
- batch(W): every W seconds, solve a min-cost bipartite matching (assignment problem) between
            waiting riders and idle drivers that minimizes total pickup time.

Common random numbers: for a given seed, every policy sees the same riders and drivers, so
policy differences are paired and not driven by luck in the arrival process.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

SPEED_KM_PER_MIN = 0.5  # 30 km/h


@dataclass(frozen=True)
class Config:
    city_km: float = 10.0
    n_drivers: int = 160
    horizon_min: float = 180.0
    warmup_min: float = 15.0
    dt_s: int = 5
    mean_rate_per_hr: float = 600.0
    rate_swing: float = 0.3          # rate(t) = mean * (1 + swing * sin(2*pi*t/90 min))
    hotspot_share: float = 0.6
    hotspot_sigma_km: float = 1.0
    patience_min: tuple[float, float] = (3.0, 6.0)   # uniform
    max_eta_min: float = 8.0         # do not dispatch drivers farther than this
    seed: int = 0


def l1(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Manhattan distance between rows of a (m,2) and b (n,2) -> (m,n)."""
    return np.abs(a[:, None, 0] - b[None, :, 0]) + np.abs(a[:, None, 1] - b[None, :, 1])


def generate_world(cfg: Config):
    """Riders (arrival schedule) and initial driver positions, identical across policies."""
    rng = np.random.default_rng(cfg.seed)
    n_steps = int(cfg.horizon_min * 60 / cfg.dt_s)
    t_mid = (np.arange(n_steps) + 0.5) * cfg.dt_s / 60.0
    rate_per_s = cfg.mean_rate_per_hr / 3600.0 * (1 + cfg.rate_swing * np.sin(2 * np.pi * t_mid / 90.0))
    counts = rng.poisson(rate_per_s * cfg.dt_s)
    n = int(counts.sum())
    step_idx = np.repeat(np.arange(n_steps), counts)
    req_min = (step_idx + rng.uniform(0, 1, n)) * cfg.dt_s / 60.0

    hotspots = rng.uniform(0.15, 0.85, size=(4, 2)) * cfg.city_km
    use_hot = rng.uniform(size=n) < cfg.hotspot_share
    pickup = rng.uniform(0, cfg.city_km, size=(n, 2))
    which = rng.integers(0, 4, size=n)
    hot_pts = hotspots[which] + rng.normal(0, cfg.hotspot_sigma_km, size=(n, 2))
    pickup[use_hot] = np.clip(hot_pts[use_hot], 0, cfg.city_km)
    drop = rng.uniform(0, cfg.city_km, size=(n, 2))
    patience = rng.uniform(cfg.patience_min[0], cfg.patience_min[1], size=n)

    drivers0 = rng.uniform(0, cfg.city_km, size=(cfg.n_drivers, 2))
    return {"req_min": req_min, "pickup": pickup, "drop": drop, "patience": patience,
            "step_idx": step_idx, "n_steps": n_steps, "drivers0": drivers0}


def run(cfg: Config, policy: str = "greedy", window_s: int = 0, beta: float = 0.0) -> dict:
    """Run one simulation. policy in {'greedy','batch'}; for 'batch' pass window_s (multiple of dt).

    beta >= 0 makes the batch objective age-aware: cost_ij = pickup_time_ij - beta * (minutes rider i has waited).
    With beta = 0 the objective is plain total pickup time. Age-awareness prevents starving riders who have waited longest.
    """
    w = generate_world(cfg)
    n_steps = w["n_steps"]
    n = len(w["req_min"])
    pos = w["drivers0"].copy()
    free_at = np.zeros(cfg.n_drivers)          # minutes
    busy_min = np.zeros(cfg.n_drivers)          # time spent on pickup + trips after warmup

    # arrivals grouped by step
    starts = np.searchsorted(w["step_idx"], np.arange(n_steps + 1))
    waiting: list[int] = []
    assigned = np.full(n, False)
    cancelled = np.full(n, False)
    wait_total = np.full(n, np.nan)
    pickup_eta = np.full(n, np.nan)
    batch_every = max(1, window_s // cfg.dt_s) if policy == "batch" else 1

    def assign(driver: int, rider: int, t_min: float, eta: float):
        trip_min = float(l1(w["pickup"][rider:rider + 1], w["drop"][rider:rider + 1])[0, 0] / SPEED_KM_PER_MIN)
        free_at[driver] = t_min + eta + trip_min
        pos[driver] = w["drop"][rider]
        assigned[rider] = True
        pickup_eta[rider] = eta
        wait_total[rider] = (t_min - w["req_min"][rider]) + eta
        if w["req_min"][rider] >= cfg.warmup_min:
            busy_min[driver] += eta + trip_min

    for step in range(n_steps):
        t_min = (step + 1) * cfg.dt_s / 60.0     # decisions are made at the end of each step
        waiting.extend(range(starts[step], starts[step + 1]))
        still = []
        for r in waiting:
            if t_min - w["req_min"][r] > w["patience"][r]:
                cancelled[r] = True
            else:
                still.append(r)
        waiting = still
        if not waiting:
            continue
        if policy == "batch" and (step + 1) % batch_every != 0:
            continue
        idle = np.where(free_at <= t_min)[0]
        if len(idle) == 0:
            continue
        if policy == "greedy":
            for r in list(waiting):
                idle = np.where(free_at <= t_min)[0]
                if len(idle) == 0:
                    break
                eta_all = l1(w["pickup"][r:r + 1], pos[idle])[0] / SPEED_KM_PER_MIN
                j = int(np.argmin(eta_all))
                if eta_all[j] <= cfg.max_eta_min:
                    assign(int(idle[j]), r, t_min, float(eta_all[j]))
                    waiting.remove(r)
        else:
            eta = l1(w["pickup"][waiting], pos[idle]) / SPEED_KM_PER_MIN
            age = t_min - w["req_min"][waiting]
            cost = np.where(eta <= cfg.max_eta_min, eta - beta * age[:, None], 1e6)
            rows, cols = linear_sum_assignment(cost)
            matched = []
            for i, j in zip(rows, cols):
                if cost[i, j] < 1e6:
                    assign(int(idle[j]), waiting[i], t_min, float(eta[i, j]))
                    matched.append(waiting[i])
            waiting = [r for r in waiting if r not in set(matched)]

    # metrics on riders requested after warmup and early enough to be resolved
    mask = (w["req_min"] >= cfg.warmup_min) & (w["req_min"] <= cfg.horizon_min - cfg.patience_min[1])
    req = int(mask.sum())
    done = int((assigned & mask).sum())
    canc = int((cancelled & mask).sum())
    within5 = float(np.mean((assigned & (wait_total <= 5.0))[mask]))
    waits = wait_total[mask & assigned]
    etas = pickup_eta[mask & assigned]
    measured_min = cfg.horizon_min - cfg.warmup_min
    return {
        "requests": req,
        "completion_rate": done / req,
        "cancel_rate": canc / req,
        "served_within_5min": within5,
        "mean_wait_min": float(np.mean(waits)),
        "p90_wait_min": float(np.percentile(waits, 90)),
        "mean_pickup_eta_min": float(np.mean(etas)),
        "driver_utilization": float(busy_min.sum() / (cfg.n_drivers * measured_min)),
        "deadhead_km_per_trip": float(np.mean(etas) * SPEED_KM_PER_MIN),
    }
