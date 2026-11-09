# Ride-hailing dispatch: greedy matching vs. batched optimal matching (simulation)

**One-line summary:** In a simulated marketplace, matching waiting riders to idle drivers in small batches by solving an assignment problem cut mean pickup time by 13-31% versus greedy nearest-driver dispatch, and the best choice of objective depended on how tight supply was.

> All data here is **synthetic**. This is a simulation study with explicit assumptions, not a claim about any real company's system.

## Problem
Each time riders are waiting and drivers are idle, a platform must decide who is matched to whom.
- **Greedy baseline:** serve riders first-come-first-served, each with the nearest idle driver.
- **Batched optimal:** every W seconds, solve a min-cost bipartite matching (an assignment problem) that minimizes total pickup time over everyone waiting.

Formulation for one batch, with riders i, drivers j, pickup time c_ij, decision x_ij:

    min  sum_ij c_ij x_ij     s.t.  sum_j x_ij <= 1,  sum_i x_ij <= 1,  x_ij >= 0
    (pairs with pickup time above 8 min are infeasible)

The constraint matrix is totally unimodular, so the LP has an integral optimum; the code uses the Hungarian-style solver `scipy.optimize.linear_sum_assignment`, and a unit test checks it against the LP solved with `linprog`.

**Extension (age-aware objective):** plain min-total-time matching can starve riders who have waited longest. The age-aware variant uses cost c_ij - beta * (minutes rider i has waited) with beta = 0.5.

## Simulation setup (all adjustable in `sim.py`)
- 10 km x 10 km grid city, Manhattan distances, 30 km/h.
- Riders: Poisson arrivals, about 600 per hour with a +-30% swing over time; 60% of pickups from 4 hotspots, 40% uniform; uniform dropoffs; patience uniform 3-6 minutes, then the rider cancels.
- Drivers: 120 / 160 / 200 / 240 (from clearly undersupplied to comfortable), idle at their last dropoff.
- 3-hour horizon, 15-minute warm-up, decisions every 5 seconds.
- **Common random numbers:** for a given seed all policies see the same riders and drivers, so differences are paired. 30 seeds per setting, 95% t-intervals on paired differences.

## Results (30 seeds, paired against greedy)
Mean pickup time, in minutes (batched, 5-second window, vs. greedy):

| Drivers | Greedy | Batched | Difference (95% CI) |
|---|---|---|---|
| 120 | 5.31 | 3.65 | -1.66 (-1.70, -1.62) |
| 160 | 5.08 | 3.88 | -1.21 (-1.25, -1.16) |
| 200 | 4.64 | 3.84 | -0.80 (-0.89, -0.71) |
| 240 | 4.27 | 3.73 | -0.54 (-0.63, -0.45) |

Share of requests picked up within 5 minutes (cancellations count as failures):

| Drivers | Greedy | Batched | Batched + age-aware |
|---|---|---|---|
| 120 | 6.8% | 37.7% | 32.9% |
| 160 | 20.0% | 47.0% | 43.7% |
| 200 | 35.9% | 54.1% | 52.1% |
| 240 | 47.3% | 59.6% | 58.1% |

Completion rate (difference vs. greedy, percentage points):

| Drivers | Batched | Batched + age-aware |
|---|---|---|
| 120 | +4.5 (CI +4.1, +5.0) | +4.7 |
| 160 | +0.7 (CI +0.2, +1.2) | +1.3 |
| 200 | -1.4 (CI -1.8, -1.0) | -0.7 |
| 240 | -1.3 (CI -1.6, -0.9) | -0.9 |

![policy comparison](outputs/policy_comparison.png)

## What I take from this
1. Batched optimal matching shortens pickups at every supply level; the gain is largest when supply is tight, because many riders are waiting at once and a global matching uses scarce drivers better than serving riders one at a time.
2. When supply is plentiful, the plain min-total-time objective lowers completion by about 1 point: it does not account for how long a rider has waited, so some long-waiting riders cancel. The age-aware objective recovers roughly a third to a half of that loss, at the price of a slightly lower share of very fast pickups. This is a trade-off between average pickup time and fairness to riders who have waited longest, not a free win.
3. Batch window length (5 to 30 seconds) matters much less than the choice of objective in this setup.

## Limitations
- Synthetic demand and a stylized city: no road network, traffic, driver acceptance, surge pricing, or rider-driver heterogeneity.
- Greedy here is first-come-first-served nearest-driver; real systems are more sophisticated, so absolute gains would differ.
- Parameters (patience, hotspot share, max pickup time, beta) were chosen for illustration and not tuned; a sensitivity study is the natural next step.
- No pricing: a natural extension is a surge-price rule that balances supply and demand, evaluated in the same simulator.

## Run it
```bash
pip install -r requirements.txt
python run_experiments.py 30     # writes outputs/*.csv and outputs/policy_comparison.png
pytest
```
