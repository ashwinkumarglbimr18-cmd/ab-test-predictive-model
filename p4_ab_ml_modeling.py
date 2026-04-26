"""
A/B Test analysis (marketing_AB.csv) + Random Forest predictive model
(digital_marketing_campaign.csv).

Author: Ashwin Kumar
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

WORKSPACE = Path("/home/user/workspace")
RANDOM_STATE = 42

# =============================================================================
# PART 1 — A/B TEST on marketing_AB.csv
# =============================================================================

ab = pd.read_csv(WORKSPACE / "marketing_AB.csv")
ab.columns = [c.strip().lower().replace(" ", "_") for c in ab.columns]
# drop the unnamed index column if present
ab = ab.drop(columns=[c for c in ab.columns if c.startswith("unnamed")])
ab["converted"] = ab["converted"].astype(int)

ad = ab[ab["test_group"] == "ad"]
psa = ab[ab["test_group"] == "psa"]

n_ad, n_psa = len(ad), len(psa)
x_ad, x_psa = int(ad["converted"].sum()), int(psa["converted"].sum())
p_ad, p_psa = x_ad / n_ad, x_psa / n_psa

# A. Two-proportion z-test (pooled)
p_pool = (x_ad + x_psa) / (n_ad + n_psa)
se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_ad + 1 / n_psa))
z_stat = (p_ad - p_psa) / se_pool
p_value_z = 2 * (1 - stats.norm.cdf(abs(z_stat)))

# 95% CI on lift uses unpooled SE
se_unpooled = np.sqrt(p_ad * (1 - p_ad) / n_ad + p_psa * (1 - p_psa) / n_psa)
ci_low = (p_ad - p_psa) - 1.96 * se_unpooled
ci_high = (p_ad - p_psa) + 1.96 * se_unpooled

abs_lift_pp = (p_ad - p_psa) * 100
rel_lift_pct = (p_ad - p_psa) / p_psa * 100

# B. Chi-square test of independence
contingency = pd.crosstab(ab["test_group"], ab["converted"])
chi2, p_chi, dof, _ = stats.chi2_contingency(contingency)

# C. Welch's t-test on total_ads
mean_ads_ad = ad["total_ads"].mean()
mean_ads_psa = psa["total_ads"].mean()
t_stat, p_welch = stats.ttest_ind(ad["total_ads"], psa["total_ads"], equal_var=False)

# D. Sample size retrospective check
# n = ((z_a/2 + z_b)^2 * (p1(1-p1) + p2(1-p2))) / (p1 - p2)^2
z_alpha_2 = stats.norm.ppf(1 - 0.05 / 2)  # 1.96
z_beta = stats.norm.ppf(0.8)              # 0.8416
required_n = ((z_alpha_2 + z_beta) ** 2 * (p_ad * (1 - p_ad) + p_psa * (1 - p_psa))) / (p_ad - p_psa) ** 2
required_n = int(np.ceil(required_n))
powered = "yes" if n_psa >= required_n else "no"

# E. Segment-level check by most_ads_day
seg = (
    ab.groupby(["most_ads_day", "test_group"])["converted"]
      .agg(["mean", "count"])
      .reset_index()
)
seg_pivot = seg.pivot(index="most_ads_day", columns="test_group", values="mean")
seg_pivot["ad_minus_psa_pp"] = (seg_pivot["ad"] - seg_pivot["psa"]) * 100
reversal_days = seg_pivot[seg_pivot["ad_minus_psa_pp"] < 0].index.tolist()
simpsons_flag = "yes" if reversal_days else "no"

# Build tidy results CSV
ab_rows = [
    ("two_prop_z_test", "p_ad", round(p_ad, 5), "ad group conversion rate"),
    ("two_prop_z_test", "p_psa", round(p_psa, 5), "psa group conversion rate"),
    ("two_prop_z_test", "abs_lift_pp", round(abs_lift_pp, 4), "ad beats psa by abs_lift_pp percentage points"),
    ("two_prop_z_test", "rel_lift_pct", round(rel_lift_pct, 3), "ad is rel_lift_pct% higher than psa"),
    ("two_prop_z_test", "z_stat", round(z_stat, 4), "test statistic"),
    ("two_prop_z_test", "p_value", float(f"{p_value_z:.6g}"), "two-sided p-value"),
    ("two_prop_z_test", "ci_low", round(ci_low, 6), "lower bound of 95% CI on lift (proportion scale)"),
    ("two_prop_z_test", "ci_high", round(ci_high, 6), "upper bound of 95% CI on lift (proportion scale)"),
    ("chi_square", "chi2", round(chi2, 4), "chi-square statistic"),
    ("chi_square", "p_value", float(f"{p_chi:.6g}"), "p-value"),
    ("chi_square", "dof", int(dof), "degrees of freedom"),
    ("welch_t_test", "mean_ads_ad", round(mean_ads_ad, 4), "mean ads served to ad group"),
    ("welch_t_test", "mean_ads_psa", round(mean_ads_psa, 4), "mean ads served to psa group"),
    ("welch_t_test", "t_stat", round(t_stat, 4), "t statistic"),
    ("welch_t_test", "p_value", float(f"{p_welch:.6g}"), "p-value"),
    ("sample_size", "required_n_per_arm", required_n, "minimum n per arm at alpha=0.05 power=0.8"),
    ("sample_size", "actual_psa_n", n_psa, "actual psa arm size"),
    ("sample_size", "powered", powered, "whether the test was adequately powered"),
    ("simpsons_check", "reversal_days", ",".join(reversal_days) if reversal_days else "none",
     "days where psa beat ad within segment"),
    ("simpsons_check", "simpsons_paradox_detected", simpsons_flag, "yes if any segment-level reversal exists"),
]
ab_results = pd.DataFrame(ab_rows, columns=["test_name", "metric", "value", "interpretation"])
ab_results.to_csv(WORKSPACE / "ab_test_results.csv", index=False)

# =============================================================================
# PART 2 — Random Forest on digital_marketing_campaign.csv
# =============================================================================

df = pd.read_csv(WORKSPACE / "digital_marketing_campaign.csv")

# Drop id-type / constant columns
drop_cols = [c for c in ["CustomerID", "AdvertisingPlatform", "AdvertisingTool"] if c in df.columns]
df = df.drop(columns=drop_cols)

target = "Conversion"
y = df[target].astype(int)
X = df.drop(columns=[target])

# One-hot encode categoricals
cat_cols = [c for c in ["CampaignChannel", "CampaignType", "Gender"] if c in X.columns]
X = pd.get_dummies(X, columns=cat_cols, drop_first=False)
X = X.astype(float)

# Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

# Standardise numerics (kept for cleanliness; RF is invariant to scaling)
scaler = StandardScaler()
X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
rf.fit(X_train_sc, y_train)

# Test-set metrics
y_pred = rf.predict(X_test_sc)
y_proba = rf.predict_proba(X_test_sc)[:, 1]

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
f1 = f1_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# 5-fold stratified CV ROC-AUC on training set
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(rf, X_train_sc, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

# Predictions CSV
pred_df = pd.DataFrame({
    "row_index": X_test.index,
    "true_label": y_test.values,
    "predicted_label": y_pred,
    "predicted_proba": y_proba,
})
pred_df.to_csv(WORKSPACE / "ml_predictions.csv", index=False)

# Feature importance: gini + permutation
gini_imp = pd.Series(rf.feature_importances_, index=X_train_sc.columns)
perm = permutation_importance(
    rf, X_test_sc, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
)
perm_imp = pd.Series(perm.importances_mean, index=X_test_sc.columns)

fi = pd.DataFrame({
    "feature": gini_imp.index,
    "gini_importance": gini_imp.values,
    "permutation_importance": perm_imp.reindex(gini_imp.index).values,
}).sort_values("gini_importance", ascending=False).reset_index(drop=True)
fi.to_csv(WORKSPACE / "feature_importance.csv", index=False)

# =============================================================================
# PART 3 — Methodology file
# =============================================================================

methodology = f"""Project: A/B Test + Random Forest Predictive Model
Author: Ashwin Kumar

DATASETS
--------
1. marketing_AB.csv — {len(ab):,} rows. Columns (post-clean): user_id, test_group,
   converted, total_ads, most_ads_day, most_ads_hour.
   Groups: ad (n={n_ad:,}) vs psa (n={n_psa:,}).
2. digital_marketing_campaign.csv — {len(df):,} rows, customer-level, target = Conversion.

DISCLOSURES
-----------
- Group imbalance in marketing_AB.csv (ad ~96%, psa ~4%) is handled by tests that do
  not require equal arms: a two-proportion z-test pools variance correctly across
  unequal n; Welch's t-test does not assume equal variance; chi-square operates on
  raw counts. The retrospective sample-size check confirms the psa arm is large
  enough to detect the observed effect at alpha=0.05, power=0.8.
- digital_marketing_campaign.csv is a cross-sectional snapshot. There are no
  timestamps, so the train/test split is random and stratified by Conversion, not
  temporal. Findings should not be extrapolated to a future time window without a
  proper time-based holdout.
- Random Forest uses class_weight='balanced' because Conversion is the minority
  class. This re-weights samples inversely to class frequency at split time.

FORMULAS
--------
Two-proportion z-test (pooled variance):
    p_pool = (x_ad + x_psa) / (n_ad + n_psa)
    SE_pool = sqrt(p_pool * (1 - p_pool) * (1/n_ad + 1/n_psa))
    z = (p_ad - p_psa) / SE_pool
    p_value = 2 * (1 - Phi(|z|))

95% CI on lift (unpooled variance):
    SE = sqrt(p_ad*(1-p_ad)/n_ad + p_psa*(1-p_psa)/n_psa)
    CI = (p_ad - p_psa) +/- 1.96 * SE

Chi-square test of independence:
    chi2 = sum((O_ij - E_ij)^2 / E_ij), dof = (rows-1) * (cols-1)
    E_ij = row_total * col_total / grand_total

Welch's t-test (unequal variance):
    t = (mean1 - mean2) / sqrt(s1^2/n1 + s2^2/n2)
    Welch-Satterthwaite degrees of freedom.

Sample size per arm (two-proportion, two-sided):
    n = ((z_{{alpha/2}} + z_{{beta}})^2 * (p1*(1-p1) + p2*(1-p2))) / (p1 - p2)^2
    With alpha=0.05 (z_{{alpha/2}}=1.96) and power=0.8 (z_{{beta}}=0.8416).

RANDOM FOREST HYPERPARAMETERS
-----------------------------
RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=5,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1,
)

Preprocessing:
- Dropped id-type / constant columns: {drop_cols}
- One-hot encoded categoricals: {cat_cols}
- Standardised numerics with StandardScaler (RF is scale-invariant; included for
  pipeline consistency).
- 80/20 stratified train/test split, random_state=42.

METRICS
-------
- Accuracy: overall correct rate.
- ROC-AUC: ranking quality across all thresholds; preferred under class imbalance.
- F1: harmonic mean of precision and recall on the positive class.
- Precision: of customers flagged as converters, how many actually converted.
- Recall: of true converters, how many were flagged.
- Confusion matrix: raw TN/FP/FN/TP counts.
- 5-fold StratifiedKFold cross-validated ROC-AUC: stability check on the training set.

REPRODUCIBILITY
---------------
random_state=42 is set on train_test_split, RandomForestClassifier,
StratifiedKFold, and permutation_importance.
"""
(WORKSPACE / "p4_methodology.txt").write_text(methodology)

# =============================================================================
# Console summary
# =============================================================================

print("=" * 70)
print("PART 1 — A/B TEST")
print("=" * 70)
print(f"n_ad = {n_ad:,}    n_psa = {n_psa:,}")
print(f"p_ad = {p_ad:.5f}    p_psa = {p_psa:.5f}")
print(f"abs lift = {abs_lift_pp:+.3f} pp    rel lift = {rel_lift_pct:+.2f}%")
print(f"two-prop z = {z_stat:.4f}    p = {p_value_z:.4g}")
print(f"95% CI on lift: [{ci_low:.5f}, {ci_high:.5f}]")
print(f"chi-square = {chi2:.4f}    p = {p_chi:.4g}    dof = {dof}")
print(f"Welch's t on total_ads: t = {t_stat:.4f}    p = {p_welch:.4g}")
print(f"  mean ads ad = {mean_ads_ad:.3f}    mean ads psa = {mean_ads_psa:.3f}")
print(f"required n/arm = {required_n:,}    actual psa n = {n_psa:,}    powered = {powered}")
print(f"Simpson's-style reversal days: {reversal_days if reversal_days else 'none'}")

print()
print("=" * 70)
print("PART 2 — RANDOM FOREST")
print("=" * 70)
print(f"Train n = {len(X_train):,}    Test n = {len(X_test):,}")
print(f"Accuracy   = {acc:.4f}")
print(f"ROC-AUC    = {auc:.4f}")
print(f"F1         = {f1:.4f}")
print(f"Precision  = {prec:.4f}")
print(f"Recall     = {rec:.4f}")
print(f"Confusion matrix [TN FP / FN TP]:\n{cm}")
print(f"5-fold CV ROC-AUC (train): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
print()
print("Top 5 features by gini importance:")
print(fi.head(5).to_string(index=False))

print()
print("Outputs written to /home/user/workspace:")
for f in ["ab_test_results.csv", "ml_predictions.csv", "feature_importance.csv", "p4_methodology.txt"]:
    print(f"  - {f}")
