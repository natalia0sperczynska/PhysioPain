# Data audit and exclusion methodology (step 1)

This document describes how the raw PhysioPain data are checked before any analysis of the
relationship between self-reported pain and physiological signals, and how participants are
excluded. The audit is implemented in the `audit/` package and run with `python -m audit`;
all thresholds are in `config/config_signals.yaml`. Results are explored in
`notebooks/Audit_Results.ipynb`.

## 1. Scope and principles

1. **Raw, measured signals only.** The audit reads the raw EEG files (NeuroSky, 1 Hz) and the
   raw Empatica E4 archives (ACC 32 Hz, BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz). The processed
   versions published with the dataset are not used: they are interpolated to common
   sampling rates and smoothed, which creates samples that were never measured.
2. **The participant is the unit of analysis.** Each participant has one pain rating for the
   whole session, so every decision (inclusion, exclusion, category) is made per participant,
   never per sample.
3. **Rules are fixed before the pain analysis.** Thresholds are written in the configuration
   file before pain–signal relationships are examined, so that exclusions cannot be tuned to
   the results.
4. **Nothing is hard-coded about individual participants.** Problems (e.g. copied recordings)
   are detected by the checks. Individual decisions taken after review are recorded, with a
   reason, in `exclusions.manual` in the configuration and appear in the output.
5. **Exclusions are per modality.** A participant with good EEG and an unusable watch
   recording stays in the EEG analyses, and vice versa.
6. **Everything is reported.** Every failed check is written to `findings.csv`, including
   harmless ones, so the audit can be reproduced and reviewed.

## 2. Data sources

| Source | Location | Content used |
|---|---|---|
| Survey | `SURVEY_DATA/survey_answers_en.xlsx` | ID, age, sex, pain type, five pain-intensity Likert items, 20 McGill word groups |
| EEG | `EEG DATA/RAW EEG DATA (1Hz)/Categorical/<category>/S###.csv` and `All/` | `time`, 8 band powers, Attention, Meditation, `totPwr`, in-file `id` and `pain_type` |
| Watch | `WATCH DATA/RAW WATCH DATA/Categorical/<category>/S###.zip` and `All/` | `ACC.csv`, `BVP.csv`, `EDA.csv`, `TEMP.csv` (header: start time and sampling rate) |

The pain category of a participant is taken from the **folder** of the EEG file (or of the watch
file if there is no EEG). The survey answer and the label written inside the EEG file are
checked against it.

Survey-derived variables:

- **PPI** — answer to *"How severe is your pain now?"* mapped to 0–4
  (*Not severe at all* = 0 … *Very severe* = 4), as defined in `config_survey.yaml`.
- **NWC** — number of McGill word groups in which a word was chosen (0–20), following
  Melzack (1975).

## 3. Audit pipeline

| Stage | Module | What happens |
|---|---|---|
| 1. Survey | `audit/survey.py` | IDs normalised to `S###`; PPI and NWC computed; answers checked |
| 2. Files | `audit/inventory.py` | every file listed with a content hash; broken, empty, duplicated or misplaced files reported |
| 3. Master table | `audit/inventory.py` | survey joined with the file inventory, one row per ID; categories compared across sources |
| 4. Recordings | `audit/recordings.py` | each file read once; time axis, value ranges, stuck sensors and integrity checked; coverage computed |
| 5. Between participants | `audit/run.py`, `audit/copies.py` | EEG vs watch duration, shared session starts, copied data |
| 6. Exclusions | `audit/exclusions.py` | rules applied; `subjects.csv` and `findings.csv` written |

Severity levels: **ERROR** — data cannot be used without a decision; **WARN** — needs a manual
look; **INFO** — known or harmless.

## 4. Checks

### 4.1 Survey

| Check | Rationale |
|---|---|
| IDs without a number, duplicated IDs (ERROR if the answers differ) | an ID links the survey to the recordings; an ambiguous ID makes the label ambiguous |
| different IDs with identical answers to every question (timestamps ignored) | a copied row would duplicate a participant |
| empty, unknown or contradictory pain type (e.g. *No pain* together with a pain type) | the pain label is the outcome variable |
| Likert answers outside the defined scale | they would silently become missing values |
| "No pain" with chosen McGill words or PPI > 0; pain without intensity or without words | inconsistent answers affect pain scores |
| missing age or age outside 18–`age_max` (35) | the study population is young adults; older participants are outside it |

### 4.2 Files and IDs

| Check | Rationale |
|---|---|
| empty files, corrupted ZIP archives, E4 archives without one of the four sensors | the modality cannot be read |
| file names not of the form `S###` | IDs could not be matched |
| one participant in several category folders; file only in `All/` | the pain category is ambiguous or unknown |
| the `All/` copy differs from the category copy | two versions of one recording exist |
| identical file content for two participants (CSV byte by byte; ZIP by the files inside, ignoring archive dates) | the recording cannot belong to both people |
| recording without a survey answer | no pain label |
| EEG and watch files in different category folders; folder category not among the survey answers | conflicting pain labels |

### 4.3 EEG recordings (NeuroSky)

Value ranges follow the NeuroSky MindSet Communications Protocol: band powers are 3-byte
unsigned integers (0–16 777 215) without units; Attention and Meditation range 0–100, where
0 means that no reliable value could be computed, and eSense values are not updated while the
signal is poor.

| Check | Rationale |
|---|---|
| `id` and `pain_type` written inside the file vs file name and folder | detects misfiled or renamed recordings |
| `obs` counter not 1..n; repeated timestamps (the last two rows of every file share a timestamp — a known artefact, INFO) | logging errors |
| time going back: by less than `max_time_jitter_s` (1 s) = clock jitter (INFO), by more = ERROR | timestamps carry jitter of a few tenths of a second; a larger step back means reordered or merged data |
| missing seconds (`time` gaps) | Bluetooth drop-outs; a missing measurement is a missing **row**, so gaps are computed from `time`, not from empty cells |
| values outside the device range (ERROR); empty, constant or > 20 % missing columns; ≥ 60 s of an identical value (stuck sensor); identical columns | technical faults |
| `totPwr` ≠ sum of the 8 bands | in correct files `totPwr` is exactly the sum; a mismatch indicates edited or damaged rows |
| ≥ 1 % fully repeated rows of band powers | duplicated logging |
| recording shorter than `min_duration_min` (15 min) | the protocol was ~20 minutes |

### 4.4 Watch recordings (Empatica E4)

Device ranges: ACC ±2 g stored in units of 1/64 g (−128…127); EDA cannot be negative.

| Check | Rationale |
|---|---|
| sampling rate in the header ≠ expected rate; start times or lengths of the four sensors differ (> 1 s / > 2 s) | header inconsistencies break time alignment |
| values outside the device range (ERROR), skin temperature outside `temp_range_c` (WARN) | technical faults / watch off the wrist |
| stuck sensor (≥ 60 s identical value); INFO for temperature and ACC, which change slowly and are quantised | constant runs are normal for these signals at rest |
| recording shorter than `min_duration_min` | as for EEG |

### 4.5 Between participants and modalities

| Check | Rationale |
|---|---|
| EEG and watch durations differ by > `max_duration_diff_min` (3 min) | both devices recorded the same session |
| identical E4 session start time for two participants | sessions were individual; a shared start indicates a copy or a logging error |
| copied data (below) | a recording cannot belong to two people |

**Copy detection** is run for every column of the EEG and of each E4 sensor:

1. **Exact copy** — the whole column is identical for two participants.
2. **Partial copy** — every window of `copy_window` (30) consecutive samples gets a hash;
   identical hashes for two participants at a constant time offset mark a copied segment.
   The same search within one recording at a different position detects looped logging
   (repeated segment). Flat windows (few value changes) and windows that occur in more than
   ten participants are skipped, because they match by chance.
3. **Near copy** — the correlation of sample-to-sample differences ≥ `near_copy_r` (0.999)
   detects a rescaled copy or a copy with added noise.

**Coverage** of a partial copy = shared windows / windows of the shorter recording.
Matches below `copy_min_coverage` (10 %) are ignored. Severity is ERROR when coverage ≥
`copy_error_coverage` (50 %) or when the match appears in two or more columns at the same time
(several channels cannot agree by chance), and WARN otherwise.

### 4.6 Severity of every check

| Check (name in `findings.csv`) | Severity | Condition | Module |
|---|---|---|---|
| **Survey** | | | |
| `SURVEY_BAD_ID` | ERROR | ID without a number | `survey.py` |
| `SURVEY_DUPLICATE_ID` | ERROR / WARN | same ID twice: different answers = ERROR, identical answers = WARN | `survey.py` |
| `SURVEY_IDENTICAL_ANSWERS` | WARN | two IDs with identical answers to every question | `survey.py` |
| `SURVEY_NO_PAIN_TYPE` | ERROR | pain type left empty | `survey.py` |
| `SURVEY_UNKNOWN_PAIN_TYPE` | ERROR | pain type not among the known categories | `survey.py` |
| `SURVEY_NO_PAIN_AND_PAIN` | ERROR | "No pain" ticked together with a pain type | `survey.py` |
| `SURVEY_UNKNOWN_LIKERT` | WARN | Likert answer outside the defined scale | `survey.py` |
| `SURVEY_NO_PAIN_WITH_ANSWERS` | WARN | "No pain" with McGill words or PPI > 0 | `survey.py` |
| `SURVEY_PPI_MISSING` | WARN | pain type given, no intensity | `survey.py` |
| `SURVEY_PAIN_WITHOUT_WORDS` | WARN | pain type given, no McGill word group | `survey.py` |
| `SURVEY_AGE_MISSING` | WARN | age missing | `survey.py` |
| `SURVEY_AGE_OUT_OF_RANGE` | WARN | age outside 18–35 (exclusion is done by the age rule, section 6) | `survey.py` |
| **Files and IDs** | | | |
| `BAD_FILE` | ERROR | empty file, corrupted ZIP, E4 archive without a sensor | `inventory.py` |
| `LOAD_FAILED` | ERROR | the file cannot be read | `run.py` |
| `MULTIPLE_CATEGORIES` | ERROR | the same participant in several category folders | `inventory.py` |
| `ALL_DIFFERS_FROM_CATEGORY` | ERROR | the `All/` copy differs from the category copy | `inventory.py` |
| `IDENTICAL_FILE_ACROSS_SUBJECTS` | ERROR | identical file content for two participants | `inventory.py` |
| `NOT_IN_SURVEY` | ERROR | recording without a survey answer | `inventory.py` |
| `CATEGORY_EEG_VS_WATCH` | ERROR | EEG and watch files in different category folders | `inventory.py` |
| `CATEGORY_VS_SURVEY` | ERROR | folder category not among the survey answers | `inventory.py` |
| `BAD_FILENAME` | WARN | file name not of the form `S###` | `inventory.py` |
| `ONLY_IN_ALL` | WARN | file only in `All/`, category unknown | `inventory.py` |
| `NO_EEG`, `NO_WATCH` | WARN / INFO | participant in the survey without that file (INFO for abdominal pain, no recordings by design) | `inventory.py` |
| `NOT_IN_ALL` | INFO | file only in the category folder | `inventory.py` |
| **EEG recordings** | | | |
| `ID_IN_FILE` | ERROR | `id` inside the file ≠ file name | `recordings.py` |
| `LABEL_IN_FILE` | ERROR | `pain_type` inside the file ≠ folder | `recordings.py` |
| `NON_MONOTONIC_TIME` | ERROR | time goes back by ≥ 1 s | `recordings.py` |
| `TIME_JITTER` | INFO | time goes back by < 1 s | `recordings.py` |
| `DUPLICATE_TIMESTAMPS` | WARN / INFO | repeated timestamps; INFO if only the last two rows (known artefact) | `recordings.py` |
| `TIME_GAPS` | INFO | missing seconds (used by the exclusion rule > 20 %) | `recordings.py` |
| `OBS_NOT_SEQUENTIAL` | WARN | `obs` counter is not 1..n | `recordings.py` |
| `TOTPWR_MISMATCH` | WARN | `totPwr` ≠ sum of the 8 bands | `recordings.py` |
| `DUPLICATE_ROWS` | WARN | ≥ 1 % fully repeated rows of band powers | `recordings.py` |
| `SHORT_RECORDING` | WARN | shorter than 15 min | `recordings.py` |
| **Watch recordings** | | | |
| `WRONG_SAMPLING_RATE` | ERROR | header sampling rate ≠ expected | `recordings.py` |
| `SENSOR_START_MISMATCH` | WARN | start times of the four sensors differ by > 1 s | `recordings.py` |
| `SENSOR_DURATION_MISMATCH` | WARN | lengths of the four sensors differ by > 2 s | `recordings.py` |
| `SHORT_RECORDING` | WARN | shorter than 15 min | `recordings.py` |
| **Every signal column (EEG and watch)** | | | |
| `OUT_OF_RANGE` | ERROR / WARN | outside the device range = ERROR (EEG bands, Attention/Meditation, ACC, EDA); skin temperature outside 20–45 °C = WARN | `recordings.py` |
| `ALL_NAN_COLUMN` | ERROR | the whole column is empty | `recordings.py` |
| `IDENTICAL_COLUMNS` | ERROR | two columns hold the same values | `recordings.py` |
| `CONSTANT_COLUMN` | WARN | one value in the whole column | `recordings.py` |
| `MANY_NAN` | WARN | > 20 % empty cells in a column | `recordings.py` |
| `FROZEN_RUN` | WARN / INFO | ≥ 60 s of an identical value; INFO for temperature and ACC (slow, quantised) | `recordings.py` |
| **Between participants** | | | |
| `EXACT_COPY` | ERROR | a whole column identical for two participants | `copies.py` |
| `NEAR_COPY` | ERROR | correlation of sample-to-sample differences ≥ 0.999 | `copies.py` |
| `PARTIAL_COPY` | ERROR / WARN | copied segment: ERROR if coverage ≥ 50 % or in ≥ 2 columns, otherwise WARN (< 10 % ignored) | `copies.py` |
| `REPEATED_SEGMENT` | ERROR / WARN | the same segment twice within one recording; same rule as above | `copies.py` |
| `DURATION_EEG_VS_WATCH` | WARN | EEG and watch durations differ by > 3 min | `run.py` |
| `SAME_SESSION_START` | WARN | identical E4 start time for two participants | `run.py` |

The severity only decides who is flagged for review (`needs_review`: at least one ERROR and
still in an analysis). Exclusions are made only by the rules in section 6.

## 5. Coverage measures

All measures are computed per participant on the full recording.

| Measure | Definition |
|---|---|
| `eeg_duration_min` | (last − first timestamp + 1 s) / 60 |
| `eeg_missing_pct` | 100 × (expected seconds − seconds with a row) / expected seconds |
| `eeg_esense_valid_pct`, `eeg_clean_min` | seconds where Attention > 0, Meditation > 0 and the pair is not repeated ≥ `esense_stale_s` (5) times in a row; as % and in minutes |
| `watch_duration_min` | length of the shortest of the four sensors |
| `watch_motion_pct` | % of 1-s windows in which the SD of the acceleration magnitude exceeds `motion_std_g` (0.05 g) |
| `watch_eda_no_contact_pct` | % of 1-s windows with any EDA sample below `eda_floor_us` (0.01 µS) |
| `watch_off_wrist_pct` | % of 1-s windows with skin temperature outside `temp_range_c` (20–45 °C) |
| `watch_clean_min` | minutes of 1-s windows with none of the three problems above |

The EEG files contain no POOR_SIGNAL value, so eSense validity is used as the available
proxy of contact quality.

## 6. Exclusion rules

| Rule | Scope | Threshold (config key) | Rationale |
|---|---|---|---|
| whole recording identical to another participant's (`EXACT_COPY`, `IDENTICAL_FILE_ACROSS_SUBJECTS`) | all analyses, both participants | — | it is unknown whose recording it is |
| not in the survey | all analyses | — | no pain label |
| age above the limit | all analyses | `cleaning.age_max` = 35 (`config_survey.yaml`) | outside the study population |
| manual decision after review | all analyses | `exclusions.manual` | documented case-by-case decision |
| no file / file cannot be read | that modality | — | no data |
| too little valid eSense | EEG | `quality.min_clean_min` = 5 min | not enough usable EEG |
| too many missing seconds | EEG | `exclusions.eeg_max_missing_pct` = 20 % | per-participant EEG features would rest on an incomplete recording |
| too little clean watch signal | watch | `quality.min_clean_min` = 5 min | not enough usable E4 data |

Any other ERROR does not exclude automatically. It marks the participant as `needs_review`
(only if they are still in at least one analysis). After review, the decision is either
recorded in `exclusions.manual` with a reason, or the participant is kept and the decision is
noted here (section 8).

## 7. How the thresholds were set

The thresholds were set from the device specifications and the study protocol, and adjusted
once after the first audit run (11 November 2026) for checks that turned out not to work as
intended. They were not adjusted with respect to pain.

- **Time jitter (1 s).** EEG timestamps step by 0.9–1.1 s; two files (S074, S084) contained a
  single step back of 0.4 s and 0.7 s within otherwise straight time axes, i.e. clock jitter
  and not reordered data. Steps back of at least one full sample interval (1 s) remain ERRORs.
- **EEG missing seconds (20 %).** In the first run valid eSense was 98.4–99.8 % for every
  participant (the invalid share being the first ~3 s of warm-up), so eSense validity does not
  separate good from bad EEG recordings. Missing seconds varied from 0 to ~28 % and are used
  as the EEG quality criterion instead; 20 % keeps at least ~16 of ~20 minutes. The same
  threshold (> 20 % data loss) is named as a quality criterion by the dataset authors
  (Toktay et al., 2025, section 4.4).
- **Copy coverage (10 % / 50 %, two columns).** Skin temperature is quantised (0.02 °C) and
  often alternates between neighbouring values, so short windows match between unrelated
  participants. In the first run such chance matches covered 4–5 % of the recording in a
  single column. The minimum coverage of 10 % removes them while still detecting a copied or
  looped segment of about 2 minutes or longer in a 20-minute recording.
- **Movement (0.05 g), EDA contact (0.01 µS), temperature (20–45 °C).** Starting values from
  the E4 sensor characteristics; the distributions are shown in the audit notebook. In the
  first run lost EDA contact was ≈ 0.08 % of seconds (the first sample of the E4 recording)
  and no participant had off-wrist temperature.
- **Minimum clean signal (5 min).** A quarter of the ~20-minute protocol; a lenient floor for
  computing per-participant features.

## 8. Decisions requiring review

Each `needs_review` participant is reviewed in section 7 of `notebooks/Audit_Results.ipynb`
(the participant's row, all findings and a plot of the problem: EEG time axis for time errors,
the two signals overlaid at the reported offset for copies). The decision is recorded in
`exclusions.manual` (if excluded) and in the table below (always).

| Participant(s) | Finding | Decision |
|---|---|---|
| S059, S071 | survey: *Abdominal pain*; folder: *Menstrual pain* | **kept, as menstrual pain** (see below) |
| S074, S084 | time going back by < 1 s | resolved: clock jitter (INFO) |
| S009/S078, S036/S064 | partial copies of skin temperature, 4–5 % coverage | resolved: chance matches below `copy_min_coverage` |

**S059 and S071.** Both are women who ticked *Abdominal pain* in the survey; the dataset
authors placed their recordings in the *Menstrual pain* folder. The published description has
no abdominal-pain group and reports 11 participants with menstrual pain, which equals the size
of that folder including these two, so the authors classified abdominal pain as menstrual pain.
Both participants report clear pain (PPI 3 and 2; 15 and 14 McGill word groups) and have
almost complete recordings (0.6 % and 1.5 % missing EEG seconds, little movement). They are
therefore kept and labelled *Menstrual pain*. Analyses that do not use the pain type (pain vs
no pain, pain intensity) are unaffected by this label; every analysis that compares pain types
is repeated without these two participants as a sensitivity analysis.

## 9. Final sample

Audit of 11 November 2026 (`results/audit/subjects.csv`).

| Stage | Participants |
|---|---|
| IDs in the survey and/or the recording folders | 99 |
| survey only, no physiological recording | −7 |
| with at least one recording | 92 |
| excluded from all analyses: identical recordings (S005, S006) | −2 |
| excluded from all analyses: age above 35 (39, 44, 52 and 64 years) | −4 |
| **eligible (at least one modality)** | **86** |
| EEG: no recording | −9 |
| EEG: > 20 % missing seconds | −3 |
| **EEG analyses** | **74** |
| E4: no recording | −5 |
| **E4 analyses** | **81** |
| **both modalities** | **69** |

No participant was excluded for too little valid eSense or too little clean E4 signal.

| Pain category (folder) | Eligible | EEG | E4 | Both |
|---|---|---|---|---|
| Headache | 29 | 29 | 26 | 26 |
| Back/neck/waist pain | 31 | 23 | 29 | 21 |
| Menstrual pain | 11 | 10 | 11 | 10 |
| No pain | 15 | 12 | 15 | 12 |
| **Total** | **86** | **74** | **81** | **69** |

Before exclusions the category folders hold 30 (headache), 34 (back/neck/waist), 11 (menstrual)
and 17 (no pain) participants with recordings, whereas the dataset publication reports 29, 30,
11 and 19 among 93 participants. The audit follows the files; the difference is reported as a
limitation of the dataset.

## 10. Limitations

- eSense validity is only a proxy for EEG contact quality; artefacts (blinks, muscle activity)
  are handled in the signal-processing step, not here.
- The movement threshold is generic; its distribution should be inspected in the notebook.
- The audit cannot tell which of two identical recordings is genuine, so both are excluded.
- The pain category relies on the folder structure published with the dataset; conflicts with
  the survey are reported but resolved manually.
- Group sizes in the files differ from those in the dataset publication (section 9).
- The menstrual-pain group is small (10–11 participants), so pain-type comparisons have low power.

## 11. Reproducibility

```
python -m audit                 # writes results/audit/subjects.csv and findings.csv
python -m audit --no-copies     # skips the copy search (faster)
```

Later analyses use `audit.exclusions.drop_excluded(df, "eeg" | "watch")`, which reads
`subjects.csv` at call time. Any change to thresholds or manual decisions requires re-running
the audit.

## References

- NeuroSky. *MindSet Communications Protocol* (ASIC_EEG_POWER, eSense and POOR_SIGNAL definitions).
- Empatica. *E4 wristband data format* (CSV headers: start time in UTC and sampling rate).
- Toktay et al. (2025). Multimodal insights into diverse pain experiences: the PhysioPain dataset. *Data in Brief*, 62, 111992.
- Melzack, R. (1975). The McGill Pain Questionnaire: major properties and scoring methods. *Pain*, 1, 277–299.
