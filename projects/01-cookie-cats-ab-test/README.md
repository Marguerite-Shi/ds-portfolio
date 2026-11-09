# Cookie Cats A/B Test: should the first gate move from level 30 to level 40?

Analysis and dashboard for a public randomized experiment on the mobile puzzle game *Cookie Cats*
(Tactile Games; dataset popularized by DataCamp and Kaggle). In the game, players hit a "gate" where they
must wait or pay to continue. For a random half of 90,189 new players the first gate was moved from
level 30 to level 40. **This is a portfolio analysis of a public dataset, not company data.**

**Recommendation: do not ship gate_40.** 7-day retention is lower with the later gate, and the
interval excludes zero.

## Key results

| Metric | gate_30 (control) | gate_40 (treatment) | Difference | 95% CI (pp) | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|
| 7-day retention (primary) | 19.02% | 18.20% | −0.82 pp (−4.3% relative) | −1.33 to −0.31 | 0.0016 | 0.0031 |
| 1-day retention (secondary) | 44.82% | 44.23% | −0.59 pp | −1.24 to +0.06 | 0.074 | 0.074 |

* **Bootstrap** (10,000 resamples) 95% interval for 7-day retention: −1.34 to −0.31 pp; gate_30 retained more
  players in 99.9% of resamples. A Beta-Binomial Bayesian check gives P(gate_30 better) ≈ 99.9%.
* **Power:** with ~44.7k players per arm, 80% power and α = 0.05, the minimum detectable 7-day effect is
  ≈ 0.74 pp. Detecting 0.5 pp would need ≈ 97,700 players per arm; 1.0 pp needs ≈ 24,700.
* **Experiment health:** split is 44,700 vs 45,489 (49.6% / 50.4%). Sample-ratio-mismatch chi-square
  p = 0.0086: below 0.05 but above the common 0.001 alarm threshold. Small (< 1 point), reported rather than
  ignored; in a real setting I would verify assignment and event logging with engineering.
* **Engagement guardrail (rounds in 14 days):** one player logged 49,854 rounds (next highest: 2,961) and
  dominates raw means, so rank-based and log-scale tests are used. Medians are 17 vs 16
  (Mann–Whitney p = 0.051; Welch on log(1+rounds) p = 0.072): no evidence that the later gate increases play.

![retention](outputs/retention_by_arm.png)

## Method

1. **Design and metrics.** Primary metric (fixed in advance): 7-day retention. Secondary: 1-day retention.
   Guardrail: rounds played.
2. **Data and health checks.** Duplicates, missing values, outliers, and a sample-ratio-mismatch test.
3. **Inference.** Two-proportion z-test (pooled SE), unpooled CI for the difference, Holm correction across the
   two retention metrics, bootstrap and Bayesian cross-checks.
4. **Skewed metric.** Mann–Whitney U and Welch t-test on log(1 + rounds); sensitivity to the extreme outlier.
5. **Power.** Minimum detectable effect and sample-size calculator.

## Limitations

* Shows *that* retention drops, not *why* (a common hypothesis is that an earlier forced break keeps the game fresh).
* No revenue or ad data, so the effect on monetization is unknown.
* Rounds played is measured after assignment (post-treatment), so segmenting by it would bias comparisons;
  it is used only as a guardrail.
* Small SRM warning (see above).

## Run it

```bash
pip install -r requirements.txt
# Download "Mobile Games A/B Testing - Cookie Cats" from Kaggle and save it as data/cookie_cats.csv
python run_analysis.py      # prints results, writes outputs/results.json and charts
streamlit run app.py        # interactive dashboard
pytest                      # unit tests for the statistics helpers
```

## Files

* `abtest.py`: statistical helpers (SRM, z-test, bootstrap, Holm, Bayesian, power, engagement tests)
* `run_analysis.py`: end-to-end analysis, results and charts
* `app.py`: Streamlit dashboard (results, experiment health, power calculator, engagement guardrail)
* `test_abtest.py`: sanity tests on known inputs
