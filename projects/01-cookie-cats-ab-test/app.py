"""
Cookie Cats A/B test dashboard (Streamlit).
Run:  streamlit run app.py
Data: public Cookie Cats experiment (Tactile Games / DataCamp / Kaggle), not company data.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import abtest as ab

st.set_page_config(page_title="Cookie Cats A/B Test", page_icon="🍪", layout="wide")


@st.cache_data
def get_data() -> pd.DataFrame:
    return ab.load_data("data/cookie_cats.csv")


df = get_data()

# ------------------------------- sidebar ----------------------------------- #
st.sidebar.header("Analysis settings")
alpha = st.sidebar.select_slider("Significance level (α)", options=[0.01, 0.05, 0.10], value=0.05)
n_boot = st.sidebar.select_slider("Bootstrap resamples", options=[1_000, 5_000, 10_000], value=10_000)
drop_outlier = st.sidebar.checkbox("Exclude extreme outlier(s) from rounds analysis", value=True)
threshold = st.sidebar.number_input("Outlier threshold (rounds in 14 days)", 1_000, 100_000, 10_000, 1_000,
                                    disabled=not drop_outlier)
st.sidebar.caption("Primary metric (pre-specified): 7-day retention. "
                   "1-day retention and rounds played are secondary / guardrail metrics.")

res = ab.run_full_analysis(df, alpha=alpha, n_boot=n_boot,
                           outlier_threshold=int(threshold) if drop_outlier else None)
r1, r7, srm, pw, en = res["retention_1"], res["retention_7"], res["srm"], res["power"], res["engagement"]

# ------------------------------- header ------------------------------------ #
st.title("🍪 Cookie Cats: should the first gate move from level 30 to level 40?")
st.caption("Randomized experiment on 90,189 new players. Control = gate_30, treatment = gate_40. "
           "Public dataset; this is a portfolio analysis, not company data.")

if r7["p_value_holm"] < alpha and r7["diff_pp"] < 0:
    st.error(f"**Recommendation: keep the gate at level 30.** {res['decision']}")
elif r7["p_value_holm"] < alpha:
    st.success(f"**Recommendation:** {res['decision']}")
else:
    st.warning(f"**Recommendation:** {res['decision']}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Players", f"{res['quality']['rows']:,}", f"{res['n_control']:,} vs {res['n_treatment']:,}", delta_color="off")
c2.metric("7-day retention (gate_30 → gate_40)", f"{r7['treatment_rate']:.2%}", f"{r7['diff_pp']:+.2f} pp vs {r7['control_rate']:.2%}")
c3.metric("p-value (Holm-adjusted)", f"{r7['p_value_holm']:.4f}", f"raw p = {r7['p_value']:.4f}", delta_color="off")
c4.metric("P(gate_30 is better), Bayesian", f"{r7['bayes']['prob_control_better']:.1%}",
          f"expected loss if shipped: {r7['bayes']['expected_loss_ship_treatment_pp']:.2f} pp", delta_color="off")

tab_res, tab_health, tab_power, tab_eng, tab_notes = st.tabs(
    ["Results", "Experiment health", "Power & sample size", "Engagement guardrail", "Method notes"])

# ------------------------------- results ----------------------------------- #
with tab_res:
    left, right = st.columns(2)
    with left:
        st.subheader("Retention by arm (point and 95% CI)")
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.3))
        for ax, (name, r) in zip(axes, (("1-day", r1), ("7-day", r7))):
            rates = [r["control_rate"] * 100, r["treatment_rate"] * 100]
            cis = [r["control_ci"], r["treatment_ci"]]
            for i, col in enumerate(("#4C78A8", "#F58518")):
                ax.errorbar([i], [rates[i]], yerr=[[rates[i] - cis[i][0] * 100], [cis[i][1] * 100 - rates[i]]],
                            fmt="o", color=col, capsize=6, ms=8)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["gate_30", "gate_40"]); ax.set_xlim(-.6, 1.6)
            ax.set_title(f"{name} retention"); ax.set_ylabel("% of players")
        fig.tight_layout(); st.pyplot(fig)
        st.caption("Intervals are drawn around each rate; the axis is not forced to start at zero, "
                   "so judge the gap by the test below, not by eye.")
    with right:
        st.subheader("Bootstrap: difference in 7-day retention")
        fig, ax = plt.subplots(figsize=(6, 3.3))
        ax.hist(r7["_boot_diffs"], bins=60, color="#4C78A8", alpha=.85)
        ax.axvline(0, color="black", ls="--"); ax.axvline(r7["diff_pp"], color="#F58518")
        ax.set_xlabel("gate_40 − gate_30 (percentage points)")
        fig.tight_layout(); st.pyplot(fig)
        st.caption(f"Gate_30 retained more players in {r7['share_control_better']:.1%} of {n_boot:,} resamples.")

    table = pd.DataFrame({
        "metric": ["retention_1 (secondary)", "retention_7 (primary)"],
        "gate_30": [f"{r1['control_rate']:.2%}", f"{r7['control_rate']:.2%}"],
        "gate_40": [f"{r1['treatment_rate']:.2%}", f"{r7['treatment_rate']:.2%}"],
        "diff (pp)": [f"{r1['diff_pp']:+.2f}", f"{r7['diff_pp']:+.2f}"],
        f"{int((1-alpha)*100)}% CI (pp)": [f"{r1['ci_low_pp']:+.2f} to {r1['ci_high_pp']:+.2f}",
                                           f"{r7['ci_low_pp']:+.2f} to {r7['ci_high_pp']:+.2f}"],
        "relative lift": [f"{r1['relative_lift_pct']:+.1f}%", f"{r7['relative_lift_pct']:+.1f}%"],
        "p (raw)": [f"{r1['p_value']:.4f}", f"{r7['p_value']:.4f}"],
        "p (Holm)": [f"{r1['p_value_holm']:.4f}", f"{r7['p_value_holm']:.4f}"],
    })
    st.dataframe(table, hide_index=True)

# ------------------------------- health ------------------------------------ #
with tab_health:
    st.subheader("Sample ratio mismatch (SRM) and data quality")
    q = res["quality"]
    a, b = st.columns(2)
    a.metric("Control share of players", f"{srm['control_share']:.2%}", "expected 50.00%", delta_color="off")
    b.metric("SRM chi-square p-value", f"{srm['p_value']:.4f}")
    if srm["alarm_0.001"]:
        st.error("SRM alarm (p < 0.001): the randomization or logging may be broken. Do not trust the result.")
    elif srm["warning_0.05"]:
        st.warning("The split is slightly off 50/50 (p < 0.05) but below the usual 0.001 alarm threshold. "
                   "The imbalance is under 1 point; in a real company I would check assignment and event logging "
                   "with engineering before treating the result as final.")
    else:
        st.success("No evidence of sample ratio mismatch.")
    st.write({
        "Rows": q["rows"], "Unique user IDs": q["unique_userids"], "Missing values": q["missing_values"],
        "Players who never played a round": f"{q['never_played_share']:.1%}",
        "Max rounds / next highest": f"{q['max_rounds']:,} / {q['second_max_rounds']:,}",
    })

# ------------------------------- power ------------------------------------- #
with tab_power:
    st.subheader("Was the test big enough?")
    st.write(f"With about {min(res['n_control'], res['n_treatment']):,} players per arm, 80% power and "
             f"α = {alpha}, the smallest 7-day retention change this test could reliably detect is "
             f"**{ab.minimum_detectable_effect(min(res['n_control'], res['n_treatment']), r7['control_rate'], alpha):.2f} pp**. "
             f"The observed effect is **{abs(r7['diff_pp']):.2f} pp**.")
    st.markdown("**Sample-size calculator**")
    k1, k2, k3 = st.columns(3)
    base = k1.number_input("Baseline rate", 0.01, 0.99, float(round(r7["control_rate"], 4)), 0.01, format="%.4f")
    mde = k2.number_input("Minimum effect to detect (pp)", 0.1, 10.0, 0.5, 0.1)
    pwr = k3.select_slider("Power", options=[0.7, 0.8, 0.9], value=0.8)
    n_need = ab.sample_size_per_arm(base, mde, alpha, pwr)
    st.metric("Players needed per arm", f"{n_need:,}", f"{2 * n_need:,} in total", delta_color="off")
    grid = np.linspace(5_000, 120_000, 100)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(grid, [ab.minimum_detectable_effect(int(n), base, alpha, pwr) for n in grid])
    ax.set_xlabel("Players per arm"); ax.set_ylabel("Minimum detectable effect (pp)")
    fig.tight_layout(); st.pyplot(fig)

# ------------------------------- engagement -------------------------------- #
with tab_eng:
    st.subheader("Guardrail: rounds played in the first 14 days")
    raw = res["engagement_no_filter"]
    e1, e2, e3 = st.columns(3)
    e1.metric("Median rounds (gate_30 / gate_40)", f"{en['median_control']:.0f} / {en['median_treatment']:.0f}")
    e2.metric("Mann–Whitney p", f"{en['mannwhitney_p']:.3f}")
    e3.metric("Welch t-test on log(1+rounds), p", f"{en['welch_log_p']:.3f}")
    st.caption(f"Rows excluded as outliers: {en['removed_rows']}. Without filtering, means are "
               f"{raw['mean_control']:.1f} vs {raw['mean_treatment']:.1f} and are dominated by one player with "
               f"{res['quality']['max_rounds']:,} rounds (next highest: {res['quality']['second_max_rounds']:,}).")
    fig, ax = plt.subplots(figsize=(7, 3))
    cap = df[df["sum_gamerounds"] <= (threshold if drop_outlier else df["sum_gamerounds"].max())]
    for v, col in ((ab.CONTROL, "#4C78A8"), (ab.TREATMENT, "#F58518")):
        ax.hist(np.log1p(cap.loc[cap["version"] == v, "sum_gamerounds"]), bins=50, alpha=.55, color=col, label=v)
    ax.set_xlabel("log(1 + rounds played)"); ax.legend()
    fig.tight_layout(); st.pyplot(fig)

# ------------------------------- notes ------------------------------------- #
with tab_notes:
    st.markdown("""
**Design.** Players were randomly assigned at install to gate_30 (control) or gate_40 (treatment).
Primary metric is 7-day retention, fixed in advance; 1-day retention and rounds played are secondary.

**Methods.** SRM chi-square check; two-proportion z-test (pooled SE) with unpooled CI for the difference;
Holm correction across the two retention metrics; bootstrap and Beta-Binomial Bayesian cross-checks;
Mann–Whitney and log-scale Welch tests for the heavily skewed rounds metric; power / MDE calculation.

**What this analysis cannot say.** It shows *that* retention is lower under gate_40, not *why* (a common
hypothesis is that an earlier forced break keeps the game fresh). There is no revenue or ad data, so the
revenue impact of the gate is unknown. Segmenting by rounds played would condition on a post-treatment
variable and bias comparisons, so it is not done here.
""")
