# Covariates and potential confounders (step 4)

This document describes which variables are treated as potential confounders of the pain–physiology
associations, how they are coded and how they are used in step 5. Pain variables: `docs/SURVEY.md`;
physiological features: `docs/FEATURES.md`.

## 1. Files

| File | Role |
|---|---|
| `config/config_survey.yaml`, section `covariates` | survey questions, answer codes, covariate sets, time-zone offset |
| `survey/covariates.py` | coding, covariate table, group description, Spearman tables, partial Spearman correlation |
| `notebooks/Covariates.ipynb` | coding check, missing values, description by pain group, associations, decisions |
| `results/covariates.csv` | output: one row per participant of the analysis sample |

Run: `python -m survey.covariates` or the notebook. Requires the audit (session time), step 2
(`results/pain_variables.csv`) and step 3 (`results/features.csv`, movement).

## 2. Why covariates

A confounder influences both the exposure (declared pain) and the outcome (physiological signals). Stress is
the main example: it raises heart rate and skin conductance and lowers heart-rate variability (Kim et al., 2018)
and is associated with higher pain reports, so a "pain ↔ HR" correlation may partly reflect stress. Adjusting
for a confounder answers the question: *is the pain–physiology association still present among participants
with the same level of the confounder?*

Covariates were selected **a priori**, from the literature and the study design, following the principle of
controlling for pre-exposure variables that are causes of the exposure, of the outcome, or of both
(VanderWeele, 2019). They were not selected by testing their association with pain or with the features, which
would tune the adjustment to the data.

**Mediation caveat.** Some covariates may also lie on the causal path (pain → stress → higher HR). Adjusting for
a mediator removes part of the real effect, so step 5 reports every association both unadjusted and adjusted;
the adjusted estimate is interpreted as conservative.

## 3. Covariates and coding

| Covariate | Source | Coding | Expected influence |
|---|---|---|---|
| `stress` | "What do you think about your stress level in your daily life?" | Low 0, Medium 1, High 2 | ↑ HR, ↑ EDA, ↓ HRV; ↑ pain report |
| `female` | "Gender (Biological)" | Male 0, Female 1 | women: higher HR, lower SDNN (Koenig & Thayer, 2016); menstrual pain only in women |
| `sleep_before_h` | "How many hours did you sleep before this test?" | middle of the interval: 0, 3.5, 5.5, 7.5, 9.5 h | sleep loss ↑ pain perception (Schrimpf et al., 2015), ↓ HRV |
| `smoked_before` | "Have you smoked before this test?" | No 0, Yes 1 | nicotine: ↑ HR, skin vasoconstriction (↓ pulse amplitude, ↓ temperature) |
| `session_hour` | E4 header start time (UTC) + 3 h (Istanbul) | hour of day, e.g. 14.5; missing → sample median (see below) | circadian rhythm of HR and skin temperature |
| `acc_motion_pct` | accelerometer, step 3 | % of seconds with movement | movement ↑ HR and EDA; restlessness may accompany pain |
| `water_before` | "How much water did you drink before this test?" | 0 nothing … 4 one litre or more | hydration: EDA, skin temperature |
| `exercise` | "How would you rate yourself based on your exercise frequency?" | 0 none/never regularly, 1 sometimes, 2 most of the time, 3 always | fitness: ↓ resting HR, ↑ HRV |
| `medication` | "Are there any medications or supplements you currently use regularly?" | No 0, Yes 1 | analgesics and other drugs: pain and autonomic responses |
| `negative_mood` | "How have you been feeling in general lately?" | 1 = stressed, tired, anxious, tense, sad, hopeless, angry, perplexed; 0 = other answers | affect: pain report and arousal |
| `sleep_problems` | "Have you had any problems falling asleep or staying asleep?" | No 0, Yes 1 | chronic sleep disturbance: HRV, pain sensitivity |
| `smoker` | "Do you smoke?" | Never 0, any other answer 1 | chronic effects of smoking |
| `age` | survey | years | narrow range (≤ 35 after cleaning) |
| `alcohol_before` | "Have you consumed alcohol before this test?" | No 0, Yes 1 | acute effect on HR; very few cases |
| `worked_during_test` | "Did you do any work during the test?" | No 0, Yes 1 | mental load during the recording; almost all answered Yes |

**Session time without a watch recording.** The EEG files contain only seconds from the start, no clock time.
For the 5 participants without an E4 recording the session hour is therefore unknown; it is replaced by the
sample median (column `session_hour_imputed` = True, option `impute_session_hour`). Sessions took place
mostly in the afternoon (interquartile range about 14:50–17:50), so the error is small, and these
participants' EEG features stay in the adjusted analyses (74 instead of 69). This affects only EEG analyses,
because these participants have no E4 features.

Every answer must be listed in the config; an unlisted answer becomes missing and is reported, so a changed
wording is never coded silently. Ordinal answers are coded by their order; the exact numbers do not matter for
rank-based analyses.

**Not used as covariates:** chronic pain condition (part of the pain construct, not a cause of it);
pain-type-specific questions (answered by one pain group only); family region, district, education, income,
profession, family situation (no direct path to the recorded signals). No question on caffeine was asked.

## 4. Covariate sets

| Set | Covariates | Use in step 5 |
|---|---|---|
| `primary` | stress, female, sleep_before_h, smoked_before, session_hour | adjusted analysis of every feature |
| `watch_only` | acc_motion_pct | added to `primary` for E4 features (HR, HRV, pulse amplitude, EDA, temperature) |
| `secondary` | water_before, exercise, medication, negative_mood, sleep_problems, smoker | sensitivity analyses, one covariate added at a time |
| `descriptive` | age, alcohol_before, worked_during_test | sample description only |

The primary set is limited to five (six for E4 features) because of sample size: with 66–81 participants per
modality this gives about 11–16 participants per adjusted variable. Movement is not used for EEG features
because the accelerometer is on the wrist, not on the headset.

**Sex and menstrual pain.** The menstrual pain group consists of women only, so sex and this pain type overlap.
For comparisons that include the menstrual group, a women-only sensitivity analysis is reported (plan, step 7).

## 5. Data-quality rules for changing the sets

Decided without looking at pain–feature associations, documented in the notebook (section 10):

- > ~10 % missing in the analysis sample → `secondary`;
- binary covariate with fewer than ~10 participants in the smaller category → `descriptive`;
- |ρ| ≥ 0.5 with another primary covariate → keep one, the other → `secondary`;
- fewer than 10 complete cases per covariate for a modality → reduce the primary set for that modality.

## 6. Adjustment method (`partial_spearman`)

Partial Spearman correlation: all variables are rank-transformed; the ranks of the feature and of the pain
variable are each regressed (least squares with intercept) on the ranks of the covariates; the residuals are
correlated (Pearson). p-value from the t distribution with n − 2 − k degrees of freedom (k covariates).
Complete cases only. The implementation was checked against `pingouin.partial_corr(method="spearman")` (identical
ρ and p). Ordinal pain models with covariates (proportional-odds regression) are described with step 5.

## 7. Outputs

`results/covariates.csv`: `subject_id`, `pain_type`, `pain_group`, `age`, every covariate of section 3.
Merge with `pain_variables.csv` and `features.csv` on `subject_id`.

## 8. Limitations

- All survey covariates are self-reported, single questions, partly with coarse answer categories.
- Daily stress is a trait-like measure, not the stress during the recording.
- No information on caffeine intake or on the timing of medication.
- Residual confounding by unmeasured variables (fitness, body mass, skin type) cannot be excluded.

## References

- Kim, H.-G., Cheon, E.-J., Bai, D.-S., Lee, Y. H., & Koo, B.-H. (2018). Stress and heart rate variability: a meta-analysis and review of the literature. *Psychiatry Investigation*, 15(3), 235–245. https://doi.org/10.30773/pi.2017.08.17
- Koenig, J., & Thayer, J. F. (2016). Sex differences in healthy human heart rate variability: a meta-analysis. *Neuroscience & Biobehavioral Reviews*, 64, 288–310. https://doi.org/10.1016/j.neubiorev.2016.03.007
- Schrimpf, M., Liegl, G., Boeckle, M., Leitner, A., Geisler, P., & Pieh, C. (2015). The effect of sleep deprivation on pain perception in healthy subjects: a meta-analysis. *Sleep Medicine*, 16(11), 1313–1320.
- VanderWeele, T. J. (2019). Principles of confounder selection. *European Journal of Epidemiology*, 34(3), 211–219. https://doi.org/10.1007/s10654-019-00501-w
