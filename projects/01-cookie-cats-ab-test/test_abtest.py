"""Sanity tests on small, known inputs (run with: pytest)."""
import numpy as np
import abtest as ab


def test_ztest_no_difference():
    r = ab.two_proportion_ztest(500, 1000, 500, 1000)
    assert abs(r["diff_pp"]) < 1e-9 and r["p_value"] > 0.99


def test_ztest_detects_large_difference():
    r = ab.two_proportion_ztest(200, 1000, 300, 1000)
    assert r["p_value"] < 1e-6 and r["diff_pp"] > 0


def test_srm_balanced_and_unbalanced():
    assert ab.srm_test(5000, 5000)["p_value"] > 0.99
    assert ab.srm_test(4000, 6000)["alarm_0.001"]


def test_holm_is_monotone_and_at_least_raw():
    adj = ab.holm_adjust({"a": 0.01, "b": 0.04})
    assert adj["a"] >= 0.01 and adj["b"] >= adj["a"] and adj["b"] >= 0.04


def test_power_roundtrip():
    n = ab.sample_size_per_arm(0.19, 1.0)
    mde = ab.minimum_detectable_effect(n, 0.19)
    assert abs(mde - 1.0) < 0.1


def test_bootstrap_ci_contains_point_estimate():
    b = ab.bootstrap_diff(500, 1000, 450, 1000, n_boot=2000)
    assert b["ci_low_pp"] < -5.0 < b["ci_high_pp"]
