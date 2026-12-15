# Survey: content, scoring and pain variables

This document describes the PhysioPain survey, how every survey-based variable is computed, and which
variables enter the correlation analyses with the physiological signals. The data audit and the
exclusion rules are described in `docs/METHODOLOGY.md`.

## 1. Files

| File | Role |
|---|---|
| `notebooks/Survey_Overview.ipynb` | description of the raw survey: all respondents, no scores |
| `notebooks/Survey_Analysis.ipynb` | McGill indices and pain variables for the analysis sample |
| `survey/survey_analysis.py` | McGill scoring (PRI(R), NWC, PPI), Cronbach's alpha, Tables III and IV |
| `survey/survey_plots.py` | plotly figures of the indices |
| `survey/pain_variables.py` | builds the per-participant pain table of the analysis sample |
| `config/config_survey.yaml` | survey column names, Likert mapping, McGill group mapping, age limit, statistics settings |
| `results/pain_variables.csv` | output: one row per participant of the analysis sample |

Order of use: `python -m audit` (step 1) → `Survey_Overview.ipynb` → `Survey_Analysis.ipynb`
(or `python -m survey.pain_variables`, which only writes the table).

## 2. The survey

Source: `SURVEY_DATA/survey_answers_en.xlsx` (English translation of the original Turkish survey,
`survey_answers_tr.xlsx`). One row per respondent, 99 respondents, 108 columns.

| Block | Columns | Answered by |
|---|---|---|
| ID and demographics | `id`, `Age`, `Gender (Biological)`, region, district | everyone |
| Lifestyle and health | sleep (usual and before the test), water intake (usual and before the test), smoking, alcohol, stress, physical activity, physical factors, ... | everyone |
| Menstruation | regularity of periods, interference of menstrual pain with daily life, ... | women (13 answers) |
| Pain type | `What is your pain type?` | everyone (4 empty) |
| Pain intensity | five Likert items (section 4.3) | respondents with pain |
| McGill word groups | `Group 1` … `Group 20` | respondents with pain |

The survey was completed after the 20-minute physiological recording. Lifestyle and health questions are
candidate covariates (step 4 of the plan) and are inspected with `show_question()` in the overview notebook.

## 3. From respondents to the analysis sample

| Stage | n |
|---|---|
| survey respondents | 99 |
| without any physiological recording | −7 |
| with at least one recording | 92 |
| excluded from all analyses (identical recordings S005/S006; age above 35) | −6 |
| **analysis sample** | **86** |

The analysis sample is defined by the data audit (`results/audit/subjects.csv`: `exclude == False` and at
least one recording). The survey notebooks do not apply exclusion rules of their own.

**Pain category.** The analysis uses the category **folder** of the participant's recordings (the same label
as for the signals), not the survey answer. The two differ for S059 and S071, who answered *Abdominal pain*
and are in the *Menstrual pain* folder; they are kept as menstrual pain (decision and rationale:
`docs/METHODOLOGY.md`, section 8). The survey answer remains available as `pain_type_survey`.

Analysis-sample categories: Headache 29, Back/neck/waist pain 31, Menstrual pain 11, No pain 15.

## 4. McGill Pain Questionnaire scoring

The survey uses a short version of the McGill Pain Questionnaire (Melzack, 1975): 20 word groups plus pain
intensity items. Scoring is implemented in `survey/survey_analysis.py`.

### 4.1 Word groups

Each `Group i` answer has the form `"<rank>-<word>"`, e.g. `"4-Throbbing"`. The rank is the position of the
word within its group, ordered from the least to the most intense word, as in Melzack's rank scoring.
`extract_ranks()` takes the leading number; an empty cell means no word was chosen from that group. A
non-empty answer without a leading number stops the scoring with an error.

The 20 groups are in a different order than in the original questionnaire. Each group is mapped to its McGill
subclass and category by matching the words (`group_info` in `config_survey.yaml`):

| Survey group | McGill subclass | Category | Words |
|---|---|---|---|
| 1 | 1 | Sensory | temporal (throbbing, beating) |
| 20 | 2 | Sensory | sudden, shooting |
| 6 | 3 | Sensory | punctate (stabbed, piercing) |
| 10 | 4 | Sensory | sharp, splitting |
| 11 | 5 | Sensory | pressure (pinching, crushing) |
| 3 | 6 | Sensory | traction (tugging, wrenching) |
| 12 | 7 | Sensory | thermal (burning, scalding) |
| 17 | 8 | Sensory | tingling, itchy, stinging |
| 16 | 9 | Sensory | dull, aching, heavy |
| 7 | 10 | Sensory | tender, tense, grinding |
| 13 | 11 | Affective | tiring, draining |
| 18 | 12 | Affective | sickening, suffocating |
| 5 | 13 | Affective | fear (frightening, terrifying) |
| 9 | 14 | Affective | punishing, cruel |
| 8 | 15 | Affective | miserable, blinding |
| 19 | 16 | Evaluative | annoying … unbearable |
| 2 | 17 | Miscellaneous | spreading, penetrating |
| 4 | 18 | Miscellaneous | tight, numb, squeezing |
| 15 | 19 | Miscellaneous | cold (chilling, freezing) |
| 14 | 20 | Miscellaneous | nagging, nauseating, torturing |

### 4.2 Pain Rating Index and Number of Words Chosen

With *r_g* the rank chosen in group *g* (0 if no word was chosen):

| Index | Definition | Range |
|---|---|---|
| `PRI_Sensory` | Σ *r_g* over the 10 sensory groups | ≥ 0 |
| `PRI_Affective` | Σ *r_g* over the 5 affective groups | ≥ 0 |
| `PRI_Evaluative` | *r_g* of the evaluative group | ≥ 0 |
| `PRI_Misc` | Σ *r_g* over the 4 miscellaneous groups | ≥ 0 |
| `PRI_Total` | Σ *r_g* over all 20 groups (= sum of the four categories, checked in the code) | ≥ 0 |
| `NWC` | number of groups with a chosen word | 0–20 |

PRI(R) uses rank values, not the scale values of the original questionnaire. NWC and PRI_Total are related
by construction: every additional word increases both.

### 4.3 Present pain intensity

Instead of Melzack's single PPI question the survey has five Likert items (`ppi_items` in the config):

| Short name | Question |
|---|---|
| `severe` | How severe is your pain now? |
| `bothersome` | How bothersome is your pain right now? |
| `interference` | How much does your pain currently affect your daily activities? |
| `unbearable` | How unbearable is your pain right now? |
| `widespread` | How widespread is your pain now? |

Answers are mapped to numbers with `ppi_levels`:

| Answer | Value used here | Value in the dataset publication |
|---|---|---|
| Not severe at all | 0 | 1 |
| Mild | 1 | 2 |
| Moderate | 2 | 3 |
| Severe | 3 | 4 |
| Very severe | 4 | 5 |

Only the order matters for rank correlations, so the 0–4 and 1–5 codings give identical results. An answer
that is not in `ppi_levels` stops the scoring with an error.

| Variable | Definition | Range |
|---|---|---|
| `PPI_Score` | value of `severe` (closest to Melzack's single PPI item) | 0–4 |
| `PPI_severe` … `PPI_widespread` | value of each item | 0–4 |
| `PPI_Composite` | mean of the five items; missing if any item is missing | 0–4 |
| `PPI_Product` | product of the five items on the 1–5 scale: Π (item + 1) | 1–3125 |

`PPI_Product` uses the 1–5 scale because on the 0–4 scale a single "not severe at all" answer would set the
whole product to 0. Its distribution is strongly skewed, so it is used only with rank (Spearman) methods.

**Internal consistency.** Cronbach's alpha of the five items:
α = k / (k − 1) · (1 − Σ σ²ᵢ / σ²ₜ), with k = 5 items, σ²ᵢ the variance of item i and σ²ₜ the variance
of the sum of the items, computed on complete cases of participants with pain. α ≥ 0.8 indicates that the
items measure one construct; in the survey respondents with pain α = 0.88.

## 5. Pain variables for the correlation analyses

Built by `build_pain_table()` in `survey/pain_variables.py`:

1. take the analysis sample from the audit (section 3), with the folder category;
2. join the survey answers by normalised ID (`S###`); a sample participant missing from the survey stops the
   build with an error;
3. for participants in the **No pain** group, fill unanswered intensity items with the lowest level
   (*Not severe at all* = 0); their empty word groups already give NWC = 0 and PRI = 0;
4. compute the McGill indices with `add_scores()`; a participant in a pain group without `PPI_Score` stops
   the build with an error;
5. add the derived variables below and save to `results/pain_variables.csv`.

Step 3 is needed because people without pain skipped the intensity questions; leaving them missing would
drop the whole no-pain group from every correlation with pain intensity.

| Variable | Definition |
|---|---|
| `pain_type` | folder category (Headache, Back/neck/waist pain, Menstrual pain, No pain) |
| `pain_group` | 1 if `pain_type` ≠ No pain, else 0 |
| `pain_now` | 1 if `PPI_Score` ≥ 1, else 0 |
| `type_headache`, `type_back`, `type_menstrual`, `type_no_pain` | 1 if `pain_type` is that category, else 0 |
| McGill indices | sections 4.2 and 4.3 |
| `pain_type_survey`, `sex`, `age` | survey answer and demographics |
| `exclude_eeg`, `exclude_watch` | from the audit; select `~exclude_eeg` for EEG and `~exclude_watch` for E4 analyses |

**Group vs. current pain.** `pain_group` reflects the stated pain condition; `pain_now` reflects pain at
the time of the survey. They differ for participants in a pain group who rated their current pain as
*not severe at all*.

### Variables used in the final correlation matrices

| Role | Variable | Reason |
|---|---|---|
| primary binary | `pain_group` | label the dataset is built on; largest contrast |
| primary intensity | `PPI_Score` | pain at the time of the recording |
| secondary intensity | `PPI_Composite` | more reliable (5 items), fewer ties |
| pain quality | `PRI_Total` | McGill descriptors; `NWC` nearly redundant |
| category | `pain_type` | the four categories compared with Kruskal–Wallis; exploratory (n ≈ 8–31) |
| sensitivity | `pain_now` | binary analysis repeated with pain = current pain |

Correlations with physiological features are Spearman correlations (ordinal, tied and skewed variables,
small groups), with the false discovery rate controlled across features. `NWC` is used only in the canonical
correlation (step 5). The five single items, `PPI_Product` and the PRI sub-scales are descriptive.

## 6. Tables and figures in `Survey_Analysis.ipynb`

| Output | Function | Participants | Content |
|---|---|---|---|
| sample sizes | — | analysis sample | participants per category and modality (EEG, E4, both) |
| participant characteristics | — | analysis sample | N, % female, age per category |
| PRI by category | `plot_pri_categories` | pain groups | mean PRI(R) per category, stacked, per pain type |
| PRI total, NWC, PPI | `plot_indices_by_pain` | pain groups | distribution per pain type |
| PPI items | `plot_ppi_items`, `cronbach_alpha` | pain groups | inter-item correlations, alpha |
| Table IV | `table_iv` | pain groups | mean of every index per pain type (as Melzack 1975, Table IV) |
| Table III | `table_iii`, `plot_ppi_correlations` | pain groups | Spearman r of PPI with NWC and PRI(R) per pain type (groups below `stats.min_n` left empty) |
| index correlations | `plot_index_correlations` | pain groups | correlation matrix of all indices |
| PPI vs PRI | `plot_ppi_vs_pri` | pain groups | scatter with Spearman rho |
| group vs current pain | — | analysis sample | cross-table `pain_type` × `pain_now` |
| candidate overlap | — | all / pain groups | Spearman matrix of the candidate pain variables |

## 7. Configuration (`config/config_survey.yaml`)

| Key | Meaning |
|---|---|
| `columns.id`, `age`, `sex`, `pain_type` | column names in the survey file |
| `columns.group_template`, `n_word_groups` | word-group columns (`Group {i}`, 20) |
| `ppi_items`, `ppi_primary` | the five Likert questions and the one used as `PPI_Score` |
| `ppi_levels` | Likert answer → number |
| `cleaning.age_max` | age limit (35), applied by the audit |
| `stats.min_n`, `stats.corr_method` | minimum group size for per-group correlations; correlation method |
| `category_order`, `group_info` | McGill categories and the mapping of the 20 groups (section 4.1) |

## 8. Limitations

- One intensity rating per participant for the whole session; no within-person variation.
- `PPI_Score` has five possible values, so many participants share a value (ties).
- The menstrual-pain group is small (about 10–11 participants); per-type results are exploratory.
- The word groups follow a translated, reordered short form of the McGill questionnaire; the mapping to the
  original subclasses was reconstructed from the words.
- Pain category follows the dataset folders; two participants' survey answers differ from it (section 3).

## References

- Melzack, R. (1975). The McGill Pain Questionnaire: major properties and scoring methods. *Pain*, 1, 277–299.
- Toktay et al. (2025). Multimodal insights into diverse pain experiences: the PhysioPain dataset. *Data in Brief*, 62, 111992.
- Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. *Psychometrika*, 16, 297–334.
