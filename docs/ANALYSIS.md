# Statistical analysis (step 5)

This document describes the tests of the association between declared pain and the physiological features.
Pain variables: `docs/SURVEY.md`; features: `docs/FEATURES.md`; covariates: `docs/COVARIATES.md`.

## 1. Files

| File | Role |
|---|---|
| `config/config_analysis.yaml` | hypotheses, families, pain variables, bootstrap and permutation settings, sensitivity analyses |
| `analysis/association.py` | analysis table, pairwise tests (unadjusted + adjusted), bootstrap CIs, FDR, families, sensitivity analyses, pain types, Dunn |
| `analysis/models.py` | combinations of the confirmatory features, canonical correlation and PERMANOVA with permutation tests |
| `analysis/plots.py` | features by group / intensity, effect heatmaps, pain types, combinations, CCA loadings, PERMANOVA, permutation null distributions |
| `notebooks/Statistical_Analysis.ipynb` | the whole analysis with explanations |
| `notebooks/EDA_Settling.ipynb` | check of the 2-minute settling period for skin conductance (section 6) |
| `results/analysis/*.csv` | output tables |

Inputs: `results/pain_variables.csv` (step 2), `results/features.csv` (step 3), `results/covariates.csv` (step 4).

## 2. Unit of analysis

One participant = one observation. Each participant contributes one value per feature (median over usable
60-s windows) and one pain rating, so windows are never treated as independent observations
(no pseudoreplication).

## 3. Pre-specified design

All settings below were fixed in `config/config_analysis.yaml` before the first pain–feature test.

### 3.1 Confirmatory family (12 tests)

| Feature | Expected with more pain | Rationale |
|---|---|---|
| `hr_mean` | higher | sympathetic activation |
| `hrv_rmssd` | lower | reduced vagal activity |
| `eda_scl` | higher | sympathetic sudomotor activity |
| `eda_scr_per_min` | higher | phasic sympathetic responses |
| `bvp_amplitude` | lower | cutaneous vasoconstriction |
| `eeg_rel_alpha` | lower | pain-related alpha suppression |

Each feature is tested against `pain_group` (pain vs no pain) and `PPI_Score` (current pain intensity, 0–4;
no-pain participants = 0). Tests are two-sided because chronic pain may also blunt autonomic reactivity; the
observed direction is reported (`direction_as_expected`). A hypothesis is supported when q < 0.05 and the
direction matches.

### 3.2 Exploratory family

All other pairs of features (`ALL_FEATURES` without `acc_motion_pct`, a covariate, and `eeg_theta_beta`,
redundant with relative theta and beta, ρ = −0.92) and pain variables (`pain_group`, `PPI_Score`, `PPI_Composite`,
`PRI_Total`), including the confirmatory features against the secondary pain variables: 17 × 4 − 12 = 56 tests.

## 4. Tests

| Pain variable | Unadjusted test | Effect size | 95 % CI |
|---|---|---|---|
| binary (`pain_group`, `pain_now`) | Mann–Whitney U, two-sided | Cliff's δ = 2U/(n₁n₀) − 1 (> 0: higher with pain) | bootstrap, resampled within each group |
| ordinal / continuous (`PPI_Score`, `PPI_Composite`, `PRI_Total`) | Spearman | ρ | bootstrap over participants |

**Adjusted analysis.** Partial Spearman correlation (`survey.covariates.partial_spearman`): all variables are
ranked, the ranks of the feature and of the pain variable are regressed on the covariate ranks, and the
residuals are correlated; p from the t distribution with n − 2 − k degrees of freedom; complete cases.
Covariates: EEG features — `primary` (stress, female, sleep_before_h, smoked_before, session_hour); E4
features — `primary_watch` (the same + acc_motion_pct). For a binary pain variable the adjusted value is a
partial rank correlation (comparable in sign and significance, not in scale, with Cliff's δ).

**Bootstrap.** 5000 resamples, percentile intervals, fixed seed (2026), so results are reproducible. The
adjusted CI re-ranks and re-fits the covariate regression in every resample.

**Multiple comparisons.** Benjamini–Hochberg FDR (q = 0.05) within each family separately (confirmatory,
exploratory, each sensitivity variant, pain types), for unadjusted (`q`) and adjusted (`q_adj`) p-values.

**Pain types.** Kruskal–Wallis across the four categories (groups with ≥ 5 participants), FDR across the
17 tested features; Dunn's post-hoc test with tie correction and Holm adjustment for features with p < 0.05.
These comparisons are exploratory: the menstrual group has only 8–11 participants, depending on the feature.

**Software.** Statistics are computed with established libraries; own code only where no library
function exists (bootstrap confidence intervals, the permutation tests of CCA and PERMANOVA).

| Computation | Function | Library |
|---|---|---|
| Spearman ρ, p | `pingouin.corr(method="spearman")` | pingouin (Vallat, 2018) |
| partial Spearman ρ, p | `pingouin.partial_corr(method="spearman")` | pingouin |
| Mann–Whitney U, p | `pingouin.mwu` | pingouin |
| Cliff's δ | own one-line formula: mean of sign(x_pain − x_no_pain) over all pairs (pingouin's `RBC` is the same number, but its sign convention changed between versions) | numpy |
| Kruskal–Wallis H, p | `pingouin.kruskal` | pingouin |
| Benjamini–Hochberg FDR | `pingouin.multicomp(method="fdr_bh")` | pingouin |
| Dunn post-hoc, Holm | `scikit_posthocs.posthoc_dunn(p_adjust="holm")` | scikit-posthocs (Terpilowski, 2019) |
| combinations: Mann–Whitney U, Spearman ρ, FDR | `scipy.stats.mannwhitneyu`, `spearmanr`, `false_discovery_control` | SciPy |
| canonical correlation | `sklearn.cross_decomposition.CCA` | scikit-learn (Pedregosa et al., 2011) |
| PERMANOVA distances | `scipy.spatial.distance.pdist` | SciPy |
| bootstrap 95 % CI (percentile, 5000 resamples) | own vectorised code (`analysis/association.py`) | numpy, scipy `rankdata` |
| CCA and PERMANOVA permutation tests, pseudo-F | own code (`analysis/models.py`) | numpy |

In the binary comparisons the adjusted bootstrap is stratified by group too, and the adjusted test is skipped when
a group has fewer than `min_group_n` participants (as the unadjusted one).

The bootstrap is own code because pingouin has no bootstrap for the partial correlation and a vectorised
version is about ten times faster than a loop over library calls; its unadjusted intervals agree with
`pingouin.compute_bootci` up to resampling noise.

## 5. Combined features

**Combinations** (`feature_combinations`). Each confirmatory feature is standardised (z-score), multiplied by
+1 or −1 according to its expected direction with pain, and averaged within each of the 2⁶ − 1 = 63 subsets of the
six features, so that features expected to change in opposite directions add up instead of cancelling out. Every
combination is tested against `pain_group` (Cliff's δ, Mann–Whitney U) and `PPI_Score` (Spearman ρ); a positive
effect means a change in the expected direction. The FDR is controlled across the 63 subsets.

**Canonical correlation (CCA).** Physiological block: the six confirmatory features; pain block: `PPI_Score`,
`PPI_Composite`, `PRI_Total`, `NWC`; all rank-transformed; participants with complete data. First canonical
correlation from `sklearn.cross_decomposition.CCA`. CCA fits its weights to the data, so the correlation is high
even without any association; the p-value therefore comes from 2000 permutations of the pain block between
participants (p = (1 + #null ≥ observed)/(1 + 2000)), and the 95th percentile of the permuted values is the
chance level. Loadings = correlations of each variable with its block's canonical variate; the dimension is
oriented so that pain loads positively.

**PERMANOVA** (`permanova`, Anderson, 2001): does the whole feature profile differ between groups? Features are
rank-transformed and standardised, Euclidean distances are computed between participants, and the pseudo-F
compares the distances between and within groups. The pseudo-F has no known distribution, so the p-value comes
from 2000 permutations of the group labels. Feature sets: the five wristband features (n = 66) and all six
confirmatory features (n = 58); groupings: `pain_group` and `pain_type`.

## 6. Sensitivity analyses (confirmatory family)

| Variant | Change | Reason (step 4) |
|---|---|---|
| current pain | `pain_now` instead of `pain_group` | pain at the time of the survey vs pain condition |
| women only | female participants, `female` removed from the covariates | menstrual pain only in women |
| + `water_before` | added to the covariates of `eda_scl`, `eda_scr_per_min` | groups differed in water intake, related to EDA |

**Settling period of the SCL** (`notebooks/EDA_Settling.ipynb`). The participants' skin conductance level is
recomputed with a 2-, 5- and 8-minute cut-off at the start of the recording and the rankings are compared with
Spearman ρ (0.998 for 5 min and 0.996 for 8 min). The tests use ranks, so a longer settling period would leave the
results practically unchanged.

## 7. Outputs (`results/analysis/`)

| File | Content |
|---|---|
| `confirmatory.csv`, `confirmatory_summary.csv` | 12 tests: n, effect, CI, p, q, adjusted effect, CI, p, q, covariates, expected direction |
| `exploratory.csv` | the same for the exploratory pairs |
| `pain_types.csv` | n and median per type, Kruskal–Wallis H, p, q |
| `feature_combinations.csv` | the 63 combinations × 2 pain variables: n, effect, p, q |
| `cca_loadings.csv` | canonical loadings (r and p printed in the notebook) |
| `permanova.csv` | pseudo-F, chance level (95th percentile of the permutations), p per feature set and grouping |
| `multivariate_summary.csv` | summary of the joint tests (combinations, CCA, PERMANOVA) |
| `sensitivity.csv` | the confirmatory family per variant |

## 8. Limitations

- One pain rating per participant; associations are between people, not within a person over time.
- `PPI_Score` has five levels, many ties; the no-pain participants form the whole level 0, so intensity
  correlations partly repeat the binary comparison (check the box plots by level).
- 58–81 participants per main test and only 10–15 of them without pain: the sample is small and unbalanced, so the tests can
  detect only large effects.
- Partial correlations assume linear relations between the ranks of the covariates and the variables.
- Adjusting for a possible mediator (stress, movement) can remove part of a real effect; both versions are
  reported.

## References

- Anderson, M. J. (2001). A new method for non-parametric multivariate analysis of variance. *Austral Ecology*, 26(1), 32–46.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society B*, 57(1), 289–300.
- Cliff, N. (1993). Dominance statistics: ordinal analyses to answer ordinal questions. *Psychological Bulletin*, 114(3), 494–509.
- Dunn, O. J. (1964). Multiple comparisons using rank sums. *Technometrics*, 6(3), 241–252.
- Hotelling, H. (1936). Relations between two sets of variates. *Biometrika*, 28(3/4), 321–377.
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
- Terpilowski, M. A. (2019). scikit-posthocs: pairwise multiple comparison tests in Python. *Journal of Open Source Software*, 4(36), 1169.
- Vallat, R. (2018). Pingouin: statistics in Python. *Journal of Open Source Software*, 3(31), 1026.
