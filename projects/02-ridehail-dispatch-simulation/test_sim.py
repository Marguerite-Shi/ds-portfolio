"""Sanity tests (run with: pytest)."""
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

from sim import Config, generate_world, run


def test_assignment_matches_lp_relaxation():
    """The batch step solves an assignment problem; its LP relaxation has the same optimum
    because the constraint matrix is totally unimodular."""
    rng = np.random.default_rng(0)
    c = rng.uniform(1, 10, size=(6, 6))
    rows, cols = linear_sum_assignment(c)
    hungarian = c[rows, cols].sum()
    n = 6
    A_eq, b_eq = [], []
    for i in range(n):                      # each rider matched once
        row = np.zeros(n * n); row[i * n:(i + 1) * n] = 1; A_eq.append(row); b_eq.append(1)
    for j in range(n):                      # each driver matched once
        col = np.zeros(n * n); col[j::n] = 1; A_eq.append(col); b_eq.append(1)
    res = linprog(c.ravel(), A_eq=np.array(A_eq), b_eq=b_eq, bounds=(0, 1), method="highs")
    assert abs(res.fun - hungarian) < 1e-6


def test_common_random_numbers_across_policies():
    cfg = Config(n_drivers=100, horizon_min=40, seed=5)
    a, b = run(cfg, "greedy"), run(cfg, "batch", 10)
    assert a["requests"] == b["requests"]


def test_world_is_reproducible():
    cfg = Config(seed=3)
    w1, w2 = generate_world(cfg), generate_world(cfg)
    assert np.array_equal(w1["req_min"], w2["req_min"]) and np.array_equal(w1["drivers0"], w2["drivers0"])


def test_more_drivers_never_hurt_completion_much():
    low = run(Config(n_drivers=100, horizon_min=60, seed=1), "greedy")["completion_rate"]
    high = run(Config(n_drivers=300, horizon_min=60, seed=1), "greedy")["completion_rate"]
    assert high > low
