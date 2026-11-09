"""Sweep supply levels and batching windows, with paired seeds; write results.csv and charts."""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from sim import Config, run

SUPPLY = [120, 160, 200, 240]
# (label, policy, window_s, beta); greedy is the baseline
POLICIES = [("batch_5s", "batch", 5, 0.0), ("batch_15s", "batch", 15, 0.0), ("batch_30s", "batch", 30, 0.0),
            ("batch_5s_age", "batch", 5, 0.5), ("batch_15s_age", "batch", 15, 0.5)]
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 30

rows = []
for n_drivers in SUPPLY:
    for seed in range(N_SEEDS):
        cfg = Config(n_drivers=n_drivers, seed=seed)
        rows.append({"drivers": n_drivers, "seed": seed, "policy": "greedy", **run(cfg, "greedy")})
        for label, pol, wsec, beta in POLICIES:
            rows.append({"drivers": n_drivers, "seed": seed, "policy": label, **run(cfg, pol, wsec, beta)})
df = pd.DataFrame(rows)
df.to_csv("outputs/results_by_seed.csv", index=False)

metrics = ["completion_rate", "served_within_5min", "mean_wait_min", "p90_wait_min", "mean_pickup_eta_min", "driver_utilization", "deadhead_km_per_trip"]
summary = df.groupby(["drivers", "policy"])[metrics].mean().round(4).reset_index()
summary.to_csv("outputs/summary_means.csv", index=False)

# paired differences vs greedy with 95% CI (t-interval over seeds)
paired = []
for n_drivers in SUPPLY:
    g = df[(df.drivers == n_drivers) & (df.policy == "greedy")].set_index("seed")
    for label, _, wsec, _ in POLICIES:
        b = df[(df.drivers == n_drivers) & (df.policy == label)].set_index("seed")
        for m in ("completion_rate", "served_within_5min", "mean_wait_min", "mean_pickup_eta_min", "driver_utilization"):
            d = (b[m] - g[m]).to_numpy()
            se = d.std(ddof=1) / np.sqrt(len(d))
            tcrit = stats.t.ppf(0.975, len(d) - 1)
            paired.append({"drivers": n_drivers, "policy": label, "metric": m,
                           "greedy": g[m].mean(), "batch": b[m].mean(),
                           "diff": d.mean(), "ci_low": d.mean() - tcrit * se, "ci_high": d.mean() + tcrit * se})
paired = pd.DataFrame(paired)
paired.to_csv("outputs/paired_vs_greedy.csv", index=False)

# charts
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, m, title in zip(axes, ["served_within_5min", "completion_rate", "mean_pickup_eta_min"],
                        ["Share of requests picked up within 5 min", "Completion rate", "Mean pickup time (min)"]):
    labels = ["greedy"] + [p[0] for p in POLICIES]
    for n_drivers in SUPPLY:
        sub = summary[summary.drivers == n_drivers].set_index("policy")
        ax.plot(range(len(labels)), [sub.loc[l, m] for l in labels], marker="o", label=f"{n_drivers} drivers")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.replace("batch_", "").replace("_age", "+age") for l in labels], rotation=30)
    ax.set_title(title); ax.set_xlabel("Policy (batch window; +age = age-aware)")
axes[0].legend()
fig.tight_layout(); fig.savefig("outputs/policy_comparison.png", dpi=160)
print(summary.to_string())
print()
print(paired[paired.metric.isin(["served_within_5min", "completion_rate", "mean_pickup_eta_min"])].round(4).to_string())
