"""
Statistical helpers for the Cookie Cats A/B test analysis.

Design choices (kept simple on purpose, every function is easy to explain):
- Treatment = gate_40, control = gate_30.
- Primary metric = 7-day retention (pre-specified). 1-day retention and rounds
  played are secondary / guardrail metrics.
- Binary metrics use a two-proportion z-test; uncertainty is cross-checked with
  a bootstrap. Skewed engagement uses rank-based and log-scale tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CONTROL, TREATMENT = "gate_30", "gate_40"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(path: str = "data/cookie_cats.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("retention_1", "retention_7"):
        df[col] = df[col].astype(bool)
    return df


def quality_checks(df: pd.DataFrame, outlier_threshold: int = 10_000) -> dict:
    n = len(df)
    return {
        "rows": int(n),
        "unique_userids": bool(df["userid"].is_unique),
        "missing_values": int(df.isna().sum().sum()),
        "arm_sizes": df["version"].value_counts().to_dict(),
        "never_played_share": float((df["sum_gamerounds"] == 0).mean()),
        "max_rounds": int(df["sum_gamerounds"].max()),
        "second_max_rounds": int(df["sum_gamerounds"].nlargest(2).iloc[-1]),
        "n_above_outlier_threshold": int((df["sum_gamerounds"] > outlier_threshold).sum()),
    }


# --------------------------------------------------------------------------- #
# Experiment health: sample ratio mismatch (SRM)
# --------------------------------------------------------------------------- #
def srm_test(n_control: int, n_treatment: int, expected_control_share: float = 0.5) -> dict:
    total = n_control + n_treatment
    expected = [total * expected_control_share, total * (1 - expected_control_share)]
    chi2, p = stats.chisquare([n_control, n_treatment], f_exp=expected)
    return {
        "chi2": float(chi2),
        "p_value": float(p),
        "control_share": n_control / total,
        # Common industry alarm threshold is p < 0.001; we also report if p < 0.05.
        "alarm_0.001": bool(p < 0.001),
        "warning_0.05": bool(p < 0.05),
    }


# --------------------------------------------------------------------------- #
# Binary metrics (retention)
# --------------------------------------------------------------------------- #
def two_proportion_ztest(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> dict:
    """Treatment minus control. Pooled SE for the test, unpooled SE for the CI."""
    p_c, p_t = x_c / n_c, x_t / n_t
    diff = p_t - p_c
    p_pool = (x_c + x_t) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = diff / se_pool
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    se_unpooled = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return {
        "control_rate": p_c,
        "treatment_rate": p_t,
        "diff_pp": diff * 100,
        "relative_lift_pct": diff / p_c * 100,
        "z": float(z),
        "p_value": float(p_value),
        "ci_low_pp": (diff - z_crit * se_unpooled) * 100,
        "ci_high_pp": (diff + z_crit * se_unpooled) * 100,
    }


def rate_ci(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson interval for a single proportion (better than Wald for plotting)."""
    z = stats.norm.ppf(1 - alpha / 2)
    p = x / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def bootstrap_diff(x_c: int, n_c: int, x_t: int, n_t: int, n_boot: int = 10_000,
                   alpha: float = 0.05, seed: int = 42) -> dict:
    """
    Non-parametric bootstrap for a difference in proportions.
    Resampling n Bernoulli(p_hat) rows with replacement is equivalent to
    Binomial(n, p_hat) / n, which is much faster than resampling 45k rows 10k times.
    """
    rng = np.random.default_rng(seed)
    p_c = rng.binomial(n_c, x_c / n_c, n_boot) / n_c
    p_t = rng.binomial(n_t, x_t / n_t, n_boot) / n_t
    diff = (p_t - p_c) * 100
    return {
        "diffs_pp": diff,
        "ci_low_pp": float(np.percentile(diff, 100 * alpha / 2)),
        "ci_high_pp": float(np.percentile(diff, 100 * (1 - alpha / 2))),
        "share_control_better": float((diff < 0).mean()),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error across metrics)."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running_max = {}, 0.0
    for i, (name, p) in enumerate(items):
        running_max = max(running_max, min(1.0, (m - i) * p))
        adjusted[name] = running_max
    return adjusted


def bayesian_prob_control_better(x_c: int, n_c: int, x_t: int, n_t: int,
                                 n_draws: int = 200_000, seed: int = 7) -> dict:
    """Beta(1,1) prior. Returns P(control > treatment) and expected loss of shipping treatment."""
    rng = np.random.default_rng(seed)
    post_c = rng.beta(1 + x_c, 1 + n_c - x_c, n_draws)
    post_t = rng.beta(1 + x_t, 1 + n_t - x_t, n_draws)
    return {
        "prob_control_better": float((post_c > post_t).mean()),
        "expected_loss_ship_treatment_pp": float(np.maximum(post_c - post_t, 0).mean() * 100),
    }


# --------------------------------------------------------------------------- #
# Power and sample size
# --------------------------------------------------------------------------- #
def minimum_detectable_effect(n_per_arm: int, baseline: float, alpha: float = 0.05,
                              power: float = 0.80) -> float:
    """Smallest absolute difference (in percentage points) detectable with the given power."""
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return float((z_a + z_b) * np.sqrt(2 * baseline * (1 - baseline) / n_per_arm) * 100)


def sample_size_per_arm(baseline: float, mde_pp: float, alpha: float = 0.05,
                        power: float = 0.80) -> int:
    """Users needed per arm to detect an absolute change of mde_pp percentage points."""
    delta = mde_pp / 100
    p1, p2 = baseline, baseline + delta
    p_bar = (p1 + p2) / 2
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / delta**2))


# --------------------------------------------------------------------------- #
# Skewed engagement metric (rounds played): guardrail
# --------------------------------------------------------------------------- #
def engagement_comparison(df: pd.DataFrame, outlier_threshold: int | None = 10_000) -> dict:
    d = df if outlier_threshold is None else df[df["sum_gamerounds"] <= outlier_threshold]
    c = d.loc[d["version"] == CONTROL, "sum_gamerounds"]
    t = d.loc[d["version"] == TREATMENT, "sum_gamerounds"]
    mw = stats.mannwhitneyu(c, t, alternative="two-sided")
    welch_log = stats.ttest_ind(np.log1p(c), np.log1p(t), equal_var=False)
    return {
        "removed_rows": int(len(df) - len(d)),
        "median_control": float(c.median()),
        "median_treatment": float(t.median()),
        "mean_control": float(c.mean()),
        "mean_treatment": float(t.mean()),
        "mannwhitney_p": float(mw.pvalue),
        "welch_log_p": float(welch_log.pvalue),
    }


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
def run_full_analysis(df: pd.DataFrame, alpha: float = 0.05, n_boot: int = 10_000,
                      outlier_threshold: int | None = 10_000) -> dict:
    arm = df.groupby("version").agg(
        n=("userid", "size"), r1=("retention_1", "sum"), r7=("retention_7", "sum"))
    n_c, n_t = int(arm.loc[CONTROL, "n"]), int(arm.loc[TREATMENT, "n"])

    out: dict = {"n_control": n_c, "n_treatment": n_t, "alpha": alpha}
    out["quality"] = quality_checks(df, outlier_threshold or 10**9)
    out["srm"] = srm_test(n_c, n_t)

    for metric, col in (("retention_1", "r1"), ("retention_7", "r7")):
        x_c, x_t = int(arm.loc[CONTROL, col]), int(arm.loc[TREATMENT, col])
        res = two_proportion_ztest(x_c, n_c, x_t, n_t, alpha)
        res["control_ci"] = rate_ci(x_c, n_c, alpha)
        res["treatment_ci"] = rate_ci(x_t, n_t, alpha)
        boot = bootstrap_diff(x_c, n_c, x_t, n_t, n_boot, alpha)
        res["bootstrap_ci_low_pp"], res["bootstrap_ci_high_pp"] = boot["ci_low_pp"], boot["ci_high_pp"]
        res["share_control_better"] = boot["share_control_better"]
        res["bayes"] = bayesian_prob_control_better(x_c, n_c, x_t, n_t)
        res["_boot_diffs"] = boot["diffs_pp"]
        out[metric] = res

    adj = holm_adjust({"retention_1": out["retention_1"]["p_value"],
                       "retention_7": out["retention_7"]["p_value"]})
    for m, p in adj.items():
        out[m]["p_value_holm"] = p

    base7 = out["retention_7"]["control_rate"]
    out["power"] = {
        "mde_retention_7_pp": minimum_detectable_effect(min(n_c, n_t), base7, alpha),
        "n_needed_for_0.5pp": sample_size_per_arm(base7, 0.5, alpha),
        "n_needed_for_1.0pp": sample_size_per_arm(base7, 1.0, alpha),
    }
    out["engagement"] = engagement_comparison(df, outlier_threshold)
    out["engagement_no_filter"] = engagement_comparison(df, None)

    primary = out["retention_7"]
    out["decision"] = (
        "Do NOT ship gate_40: 7-day retention is lower and the interval excludes zero."
        if primary["p_value_holm"] < alpha and primary["diff_pp"] < 0 else
        "Ship gate_40: 7-day retention is higher and the interval excludes zero."
        if primary["p_value_holm"] < alpha and primary["diff_pp"] > 0 else
        "Inconclusive: the 7-day retention difference is not statistically distinguishable from zero."
    )
    return out
