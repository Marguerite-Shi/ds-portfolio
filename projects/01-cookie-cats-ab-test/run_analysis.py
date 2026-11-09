"""Run the full Cookie Cats analysis: prints a summary, saves results.json and charts."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import abtest as ab

df = ab.load_data("data/cookie_cats.csv")
res = ab.run_full_analysis(df)

# ---- console summary ------------------------------------------------------ #
q, s, r1, r7, pw, en = (res[k] for k in ("quality", "srm", "retention_1", "retention_7", "power", "engagement"))
print(f"Players: {q['rows']:,} | control {res['n_control']:,} | treatment {res['n_treatment']:,}")
print(f"SRM chi-square p = {s['p_value']:.4f} (alarm at 0.001: {s['alarm_0.001']}; below 0.05: {s['warning_0.05']})")
for name, r in (("retention_1", r1), ("retention_7", r7)):
    print(f"{name}: {r['control_rate']:.2%} -> {r['treatment_rate']:.2%} | diff {r['diff_pp']:+.2f} pp "
          f"(95% CI {r['ci_low_pp']:+.2f} to {r['ci_high_pp']:+.2f}) | z={r['z']:.2f}, p={r['p_value']:.4f}, "
          f"Holm p={r['p_value_holm']:.4f} | bootstrap CI {r['bootstrap_ci_low_pp']:+.2f} to {r['bootstrap_ci_high_pp']:+.2f} "
          f"| P(control better)={r['bayes']['prob_control_better']:.3f}")
print(f"MDE (retention_7, 80% power): {pw['mde_retention_7_pp']:.2f} pp | n/arm for 0.5pp: {pw['n_needed_for_0.5pp']:,} | for 1.0pp: {pw['n_needed_for_1.0pp']:,}")
print(f"Engagement (removed {en['removed_rows']} rows): medians {en['median_control']:.0f} vs {en['median_treatment']:.0f}, "
      f"Mann-Whitney p={en['mannwhitney_p']:.3f}, log-Welch p={en['welch_log_p']:.3f}")
raw = res["engagement_no_filter"]
print(f"Engagement (no filter): means {raw['mean_control']:.1f} vs {raw['mean_treatment']:.1f}; max rounds {q['max_rounds']:,} vs next {q['second_max_rounds']:,}")
print("Decision:", res["decision"])

# ---- save numbers --------------------------------------------------------- #
clean = {k: (v if k not in ("retention_1", "retention_7") else {kk: vv for kk, vv in v.items() if kk != "_boot_diffs"})
         for k, v in res.items()}
json.dump(clean, open("outputs/results.json", "w"), indent=2, default=float)

# ---- charts --------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, (name, r) in zip(axes, (("1-day retention", r1), ("7-day retention", r7))):
    rates = [r["control_rate"] * 100, r["treatment_rate"] * 100]
    cis = [r["control_ci"], r["treatment_ci"]]
    err = [[rates[i] - cis[i][0] * 100 for i in range(2)], [cis[i][1] * 100 - rates[i] for i in range(2)]]
    # Point + 95% CI (not bars): a truncated bar axis would visually exaggerate a <1 pp gap.
    for i, (lab, col) in enumerate((("gate_30 (control)", "#4C78A8"), ("gate_40 (treatment)", "#F58518"))):
        ax.errorbar([i], [rates[i]], yerr=[[err[0][i]], [err[1][i]]], fmt="o", color=col, capsize=6, ms=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["gate_30\n(control)", "gate_40\n(treatment)"]); ax.set_xlim(-.6, 1.6)
    ax.set_title(f"{name}\nΔ {r['diff_pp']:+.2f} pp, p={r['p_value']:.4f}")
    ax.set_ylabel("% of players (95% CI)")
fig.tight_layout(); fig.savefig("outputs/retention_by_arm.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.hist(r7["_boot_diffs"], bins=60, color="#4C78A8", alpha=.85)
ax.axvline(0, color="black", ls="--"); ax.axvline(r7["diff_pp"], color="#F58518")
ax.set_xlabel("Bootstrap difference in 7-day retention (pp, gate_40 − gate_30)")
ax.set_title("Bootstrap distribution (10,000 resamples)")
fig.tight_layout(); fig.savefig("outputs/bootstrap_diff_retention_7.png", dpi=160); plt.close(fig)

n_grid = np.linspace(5_000, 120_000, 100)
mde = [ab.minimum_detectable_effect(int(n), r7["control_rate"]) for n in n_grid]
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(n_grid, mde); ax.axvline(res["n_control"], color="gray", ls=":")
ax.axhline(abs(r7["diff_pp"]), color="#F58518", ls="--", label="observed |effect|")
ax.set_xlabel("Players per arm"); ax.set_ylabel("MDE (pp, 80% power, α=0.05)")
ax.set_title("Minimum detectable effect on 7-day retention"); ax.legend()
fig.tight_layout(); fig.savefig("outputs/power_curve.png", dpi=160); plt.close(fig)
print("Saved outputs/")
