# ab-test-predictive-model

## 1. Overview

I built this project to answer two questions a performance marketer must always answer together: *did the ads actually work?* and *which customer signals predict conversion?* Part 1 is a controlled A/B test on 588,101 users measuring whether ads beat PSA control. Part 2 is a Random Forest classifier trained on a separate 8,000-customer campaign panel to identify the features that drive conversion. A/B testing alone tells me a creative works but not why; an ML model alone tells me what correlates with conversion but not whether it is causal — together they let me defend a budget decision with both an experimental result and a feature-level diagnosis.

## 2. Datasets

- [Marketing A/B Testing](https://www.kaggle.com/datasets/faviovaz/marketing-ab-testing) — 588,101 users, treatment (ad) vs control (psa).
- [Predict Conversion in Digital Marketing Dataset](https://www.kaggle.com/datasets/rabieelkharoua/predict-conversion-in-digital-marketing-dataset) — 8,000 customers with demographic, engagement, and campaign attributes; binary conversion target.

### Disclosures

1. **A/B arm imbalance.** The arms are highly imbalanced (564,577 ad vs 23,524 psa). The two-proportion z-test, chi-square test, and Welch's t-test are all robust to unequal n, and a retrospective sample-size check confirms the test is adequately powered.
2. **Cross-sectional snapshot, not time-series.** The Random Forest is trained on a cross-sectional snapshot. The train/test split is random, not temporal — any production deployment must re-validate on a time-based holdout before scoring live traffic.
3. **Class imbalance in the conversion target.** The campaign target is ~87.6% positive in the test set. ROC-AUC is the primary evaluation metric; accuracy is reported but not used in isolation. `class_weight='balanced'` is used to counter the imbalance.

## 3. Methodology

- Cleaned and standardised columns across both datasets — lowercased headers, coerced types, validated unique-user counts, and dropped duplicates.
- Ran a **two-proportion z-test** (pooled variance) on the conversion rate difference between ad and psa arms.
- Ran a **chi-square test of independence** on the `test_group × converted` contingency table as a second confirmation.
- Ran **Welch's t-test on `total_ads`** as an exposure-balance check to rule out volume as a confounder.
- Computed a **95% confidence interval on the conversion lift** using unpooled standard error.
- Performed a **retrospective sample-size check** using

  n = ((z<sub>α/2</sub> + z<sub>β</sub>)<sup>2</sup> · (p<sub>1</sub>(1−p<sub>1</sub>) + p<sub>2</sub>(1−p<sub>2</sub>))) / (p<sub>1</sub> − p<sub>2</sub>)<sup>2</sup>

  at α = 0.05 and power = 0.8.
- Ran a **Simpson's paradox check** by `most_ads_day` to confirm no segment-level reversal of the headline lift.
- Trained a **Random Forest** with `n_estimators=300`, `max_depth=12`, `min_samples_leaf=5`, `class_weight='balanced'`, `random_state=42`.
- Used an **80/20 stratified split** and **5-fold stratified cross-validation** on the training set.
- Reported **permutation importance** (`n_repeats=10`) alongside Gini importance, since permutation is unbiased toward high-cardinality features.

## 4. Key Findings

- Ads produced a **+43.1% relative lift** in conversion rate over PSA control (2.55% vs 1.79%), z = 7.37, p ≈ 1.7e-13, with a 95% CI on the difference of [+0.60 pp, +0.94 pp].
- **Welch's t on `total_ads` returned p = 0.83** — both arms received statistically equal ad volume, so the lift is driven by ad **content**, not exposure.
- The **required sample size per arm was 5,628**; the smaller PSA arm held 23,524 users, so the experiment was comfortably powered.
- The **Random Forest reached ROC-AUC = 0.82** on the 1,600-user test set, with **5-fold stratified CV = 0.83 ± 0.04** on the training set — stability is solid.
- **AdSpend is the #1 feature by permutation importance**, followed by PreviousPurchases, TimeOnSite, PagesPerVisit, and EmailClicks — engagement-time signals dominate demographics.

## 5. Strategic Recommendations

- **Scale the winning ad creative.** The lift is statistically real and the test is adequately powered — green-light full rollout.
- **Pre-register every future creative test** with MDE, power, and sample size before launch. Use 5,628 per arm as the anchor for similar baseline conversion rates.
- **Invest in engagement-time optimisation** — site speed, content depth, and internal linking. TimeOnSite and PagesPerVisit dominate demographic features in the model.
- **Treat AdSpend as a lever, not a sunk cost.** It is the #1 feature by permutation importance — build a marginal-ROI curve and shift spend toward segments the model scores highest.
- **Move to a temporal holdout** before any production scoring deployment. The current AUC is a snapshot, not a forward-looking estimate.

## 6. Files

- `ab_test_results.csv` — tidy A/B test statistics (counts, rates, z, p, CI, chi-square, Welch's t, sample-size check).
- `ml_predictions.csv` — per-row test-set predictions with predicted probability, predicted class, and ground truth.
- `feature_importance.csv` — Gini and permutation importance for every model feature.
- `p4_methodology.txt` — plain-text methodology notes and disclosures.
- `ab_lift.png` — A/B conversion-rate bars with the 95% CI on lift annotated.
- `ml_performance.png` — ROC curve and 2×2 confusion matrix for the Random Forest.
- `feature_importance.png` — top-12 features ranked by permutation importance, with Gini shown for comparison.
- `ab_ml_report.pdf` — two-page polished report covering both halves of the project.
- `p4_ab_ml_modeling.py` — analysis script that produces the CSVs and methodology file.
- `p4_charts.py` — chart generation script that produces the three PNGs.

## 7. Tools

- Python
- Pandas
- NumPy
- scikit-learn
- SciPy
- Matplotlib
- GitHub

## 8. How to Reproduce

1. Clone the repo.
2. Install dependencies:
   ```
   pip install pandas numpy scikit-learn scipy matplotlib
   ```
3. Run `p4_ab_ml_modeling.py` to produce the CSV outputs and the methodology file.
4. Run `p4_charts.py` to produce the three PNG charts.
5. Review the CSVs, PNG charts, and `ab_ml_report.pdf`.

## 9. Contact

- Email: [ashwin.kumar.glbimr18@gmail.com](mailto:ashwin.kumar.glbimr18@gmail.com)
- LinkedIn: [linkedin.com/in/ashwin-kumar-180816174](https://www.linkedin.com/in/ashwin-kumar-180816174/)
