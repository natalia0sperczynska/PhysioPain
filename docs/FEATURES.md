# Signal preprocessing and feature extraction (step 3)

This document describes how the raw recordings are cleaned and how one value per participant and feature
is obtained. The data audit is described in `docs/METHODOLOGY.md`, the pain variables in `docs/SURVEY.md`.

## 1. Files

| File | Role |
|---|---|
| `signals/windows.py` | per-second quality masks (movement, lost EDA contact) and analysis windows; shared with the audit |
| `signals/signal_preprocessing.py` | cleaning of each raw signal |
| `signals/feature_extraction.py` | window features, participant summaries, feature table of the whole sample |
| `signals/signal_analysis.py` | descriptive statistics, outlier list, group comparison with FDR (used in notebooks and step 5) |
| `signals/signal_plots.py` | plots of raw signals, group signals and feature quality checks |
| `notebooks/Signal_Features.ipynb` | step-by-step walkthrough for one participant (part A) and the whole sample (part B) |
| `notebooks/EDA_Signals.ipynb` | exploratory plots of raw signals (single participant and group) |
| `notebooks/EDA_Settling.ipynb` | check whether the 2-minute cut-off is long enough for skin conductance |
| `config/config_signals.yaml` | parameters: section `features` (this step) and `quality` (shared thresholds) |
| `results/features.csv` | output: one row per participant |
| `results/feature_windows.csv` | output: one row per participant × modality × window |

Run: `python -m signals.feature_extraction` or part B of the notebook. Requires the audit results
(`python -m audit`), which define the analysis sample and the modalities each participant is kept in.

## 2. Principles

1. **Raw, measured signals only**: EEG (NeuroSky, 1 Hz) and ACC (32 Hz), BVP (64 Hz), EDA (4 Hz), TEMP (4 Hz)
   from the Empatica E4 at their native sampling rates. No resampling or interpolation between devices.
2. **Every recording is processed on its own.** Filters and peak detectors never run across two participants.
3. **Windows and medians.** Features are computed in non-overlapping 60-s windows and summarised by the median
   over usable windows, which is robust to a few bad windows and gives every participant the same kind of value
   regardless of recording length.
4. **Quality rules before features.** A window is used or rejected by fixed rules (movement, sensor contact,
   valid beats), not by its feature values.
5. **Missing rather than unreliable.** A participant with fewer than 3 usable windows gets no value for that
   modality instead of a value based on one or two minutes.
6. **Parameters in one place** (`config_signals.yaml`), fixed before any pain analysis.

## 3. Pipeline

| Stage | What happens |
|---|---|
| 1. sample | participants of the audit's analysis sample; EEG for those kept in EEG analyses, E4 for those kept in E4 analyses |
| 2. clean | each signal cleaned as in section 5 |
| 3. masks | E4: every second marked for movement and lost EDA contact (section 4) |
| 4. windows | windows of `window_s` = 60 s from `trim_start_s` = 120 s to the end; an incomplete last window is dropped |
| 5. window features | computed in every window; every window marked usable or not |
| 6. summary | participant value = median over usable windows (EDA SCR: pooled over usable windows); NaN if < `min_windows` = 3 usable windows |

**Why skip the first 2 minutes.** Skin temperature and EDA drift while the wristband adapts to the skin, the
eSense values need several seconds to start, and participants settle after the start of the recording. The
same start is used for all signals so that the features describe the same part of the session. EDA guidelines
recommend 5–10 minutes for the electrode contact to settle, so the skin conductance level may still drift after
2 minutes. `EDA_Settling.ipynb` recomputes the level with a 5- and 8-minute cut-off: the ranking of the
participants, which the rank-based tests use, hardly changes (Spearman ρ = 0.998 and 0.996).

## 4. Quality masks and usable windows

Per-second masks use the thresholds of the data audit (`quality` section), so the audit's coverage and the
features rely on the same definitions:

| Mask | Definition | Threshold |
|---|---|---|
| movement | standard deviation of the acceleration magnitude (‖acc‖ / 64, in g) within the second | > `motion_std_g` = 0.05 g |
| lost EDA contact | any EDA sample within the second | < `eda_floor_us` = 0.01 µS |
| valid EEG second | Attention > 0, Meditation > 0 and the pair not repeated ≥ `esense_stale_s` = 5 s in a row | — |

| Modality | Window is usable when |
|---|---|
| EEG | ≥ `eeg_min_valid_frac` = 80 % of its seconds are valid EEG seconds |
| BVP | valid inter-beat intervals cover ≥ 70 % of the window **and** ≤ `max_bad_frac` = 20 % of its seconds have movement |
| EDA | ≤ `max_bad_frac` = 20 % of its seconds have movement or lost EDA contact |
| TEMP | not windowed (section 5.4) |

Movement distorts the pulse wave and evokes skin-conductance responses unrelated to pain; lost contact makes
EDA meaningless. The EEG headset reports no signal-quality value in this dataset, so eSense validity is the
available proxy (NeuroSky: eSense = 0 when no reliable value can be computed, and eSense is not updated while
the signal is poor).

## 5. Preprocessing and features

### 5.1 EEG (`eeg_window_features`)

**Cleaning.** Only valid seconds (section 4) are used. Band powers are not smoothed: the window median is
robust to single-second spikes, and smoothing would mix valid and invalid seconds.

Band groups: delta = Delta; theta = Theta; alpha = Alpha1 + Alpha2 (low + high alpha); beta = Beta1 + Beta2;
gamma = Gamma1 + Gamma2 (low + mid gamma). Total = sum of the 8 bands; non-delta total = theta + alpha + beta + gamma.

| Feature | Definition (per window, valid seconds) | Unit |
|---|---|---|
| `eeg_rel_theta` … `eeg_rel_gamma` | median over seconds of band / **non-delta total** | share (0–1) |
| `eeg_rel_delta` | median over seconds of delta / total (exploratory; artefact indicator) | share (0–1) |
| `eeg_theta_beta` | median(theta) / median(beta) | ratio |
| `eeg_alpha_beta` | median(alpha) / median(beta) | ratio |
| `eeg_attention`, `eeg_meditation` | mean eSense value | 0–100 |

**Why delta is excluded from the denominator.** The single dry electrode sits on the forehead (Fp1), where the
slowest frequencies are dominated by eye blinks, eye movements and forehead movement; a validation study of the
same device found "spectral differences at low frequencies" against a research EEG (Rieiro et al., 2019). In the
real data delta took most of the total power and relative alpha computed against the full total was almost a mirror
image of relative delta (Spearman ρ ≈ −0.95), i.e. it measured the amount of low-frequency artefact rather than alpha
activity. Relative theta, alpha, beta and gamma are therefore expressed against the non-delta total.
`eeg_rel_delta` is kept (against the full total) as an exploratory feature and a quality indicator.

Relative powers are used because the NeuroSky band powers have no units and their absolute level depends on
electrode contact and headset placement, which differ between participants. Ratios of medians are used
instead of medians of per-second ratios because single seconds with a near-zero beta power would dominate.

### 5.2 BVP: heart rate, HRV and pulse amplitude (`bvp_window_features`)

**Cleaning** (`bvp_filter_and_peaks`): Chebyshev type II band-pass, order 4, 20 dB stop-band attenuation,
0.5–5 Hz (30–300 bpm), zero-phase (`sosfiltfilt`), applied once to the whole recording; pulse peaks detected
with NeuroKit2 (`ppg_peaks`); peaks within `bvp_edge_s` = 3 s of the recording ends are dropped (filter transient).

**Inter-beat intervals** (`hr_from_peaks`, per window). IBI = time between two successive peaks. An IBI is
valid when it is within [`ibi_min`, `ibi_max`] = [0.4, 1.5] s (40–150 bpm) and within ±`rel_tol` = 30 % of the
median valid IBI of the window. Coverage = sum of valid IBIs / window length.

**Successive-difference filter for HRV** (`hr.succ_tol` = 0.2). One missed or extra peak creates a short/long pair
of IBIs that can each lie within ±30 % of the median, but their difference is several hundred ms and inflates RMSSD
(in the first run the median RMSSD was 75 ms and the maximum 186 ms, high for resting adults measured at the wrist).
For HRV only, an IBI that differs from the previous IBI by more than 20 % is also rejected — the classic criterion
of Kleiger et al. (1987). HR and coverage do **not** use this filter, so it never makes a window unusable and does
not increase the number of participants without HR.

| Feature | Definition (per window) | Unit |
|---|---|---|
| `hr_mean` | 60 / mean valid IBI (= beats per minute over the window) | bpm |
| `hrv_rmssd` | √(mean of squared differences between successive valid IBIs) | ms |
| `hrv_sdnn` | standard deviation of valid IBIs | ms |
| `bvp_amplitude` | median peak-to-trough amplitude of the filtered pulse wave (peak minus the minimum since the previous peak) | a.u. |

RMSSD uses only differences between two **adjacent** valid IBIs (after the successive-difference filter), so a rejected beat never creates an
artificial difference. Frequency-domain HRV (LF, HF, LF/HF) is not computed: it requires ≥ 2–5 minutes of clean,
uninterrupted beats, which a wrist sensor rarely provides.

**Interpretation and caveats.** Pain and stress are expected to raise HR and lower RMSSD (vagal withdrawal), and
to lower pulse amplitude (peripheral vasoconstriction). HRV from 60-s windows is ultra-short-term HRV: RMSSD is
considered acceptable at this length, SDNN less so (exploratory). pNN50 is not computed: it was almost a copy of
RMSSD (ρ ≈ 0.95) and is less reliable in short recordings. Pulse amplitude also depends on how
tightly the wristband is worn, so between-participant differences must be interpreted with care. Wrist PPG is
sensitive to movement and poor contact; participants with few usable BVP windows have no HR/HRV values.

### 5.3 EDA (`eda_window_features`)

**Cleaning** (`eda_filter`): values outside the E4 range [0.01, 100] µS → missing; Gaussian low-pass with
σ = `eda_sigma_s` = 1 s. NeuroKit2 skips its own low-pass filter at 4 Hz, so this is the only smoothing step.
Missing samples are interpolated before decomposition (NeuroKit2 cannot process gaps); their share is reported.

**Decomposition** (`eda_feature_extraction`, NeuroKit2 `eda_process`): tonic component = skin conductance
level (SCL); phasic component with detected skin conductance responses (SCR peaks and their amplitudes).

**Minimum SCR amplitude** (`eda_scr_min_amplitude` = 0.01 µS). NeuroKit2 marks every phasic bump as a peak; in the
first run a quarter of all peaks were below 0.004 µS — sensor noise and quantisation at 4 Hz, not responses. Only
peaks with amplitude ≥ 0.01 µS are counted (column `SCR_Valid`), the lower end of the conventional 0.01–0.05 µS
minimum (Boucsein et al., 2012; Dawson et al., 2017).

| Feature | Definition | Unit |
|---|---|---|
| `eda_scl` | median over usable windows of the mean tonic level in the window | µS |
| `eda_scr_per_min` | number of SCRs (≥ 0.01 µS) in usable windows / their total duration | 1/min |
| `eda_scr_amplitude` | median amplitude of these SCRs | µS |

SCR rate and amplitude are pooled over usable windows because a single 60-s window often contains no or one SCR.
EDA is not log-transformed: all later analyses use rank correlations, for which a monotone transformation
makes no difference. Low responders (flat EDA, few SCRs) are common and are not an error.

### 5.4 Skin temperature (`temp_filter`, `temp_features`)

**Cleaning:** values outside `temp_range_c` = 25–40 °C → missing (implausible wrist skin temperature);
sample-to-sample changes faster than `temp_max_jump_per_s` = 0.5 °C/s → missing (contact loss); Gaussian
smoothing with σ = `temp_sigma_s` = 2 s (sensor resolution 0.02 °C).

| Feature | Definition | Unit |
|---|---|---|
| `temp_mean` | mean temperature after `trim_start_s` | °C |
| `temp_slope` | slope of a least-squares line over the same period | °C/min |
| `temp_n` | number of samples used (quality) | — |

Temperature changes over minutes and is not affected by brief movement, so it is summarised over the whole
period rather than in windows. Peripheral vasoconstriction (e.g. during pain or stress) cools the skin, giving a
lower mean or a negative slope. The feature range (25–40 °C) is narrower than the audit's off-wrist range
(20–45 °C), which only detects a removed watch.

### 5.5 Accelerometer

| Feature | Definition | Unit |
|---|---|---|
| `acc_motion_pct` | % of seconds with movement after `trim_start_s` | % |

Used as a covariate and quality indicator, not as a pain feature.

## 6. Feature sets

| Set | Features | Role in step 5 |
|---|---|---|
| confirmatory | `hr_mean`, `hrv_rmssd`, `eda_scl`, `eda_scr_per_min`, `bvp_amplitude`, `eeg_rel_alpha` | directional hypotheses fixed in the plan, FDR within this set |
| exploratory | all other features except `eeg_theta_beta` | reported as exploratory, FDR within this set |
| not tested | `eeg_theta_beta` | computed, but redundant with relative theta and beta (ρ = −0.92) |
| covariate | `acc_motion_pct` | adjustment of the wristband features |
| quality | `eeg_n_windows`, `bvp_n_windows`, `eda_n_windows`, `temp_n` | number of usable windows behind each value |

The confirmatory set is defined in `CONFIRMATORY` (`signals/feature_extraction.py`).

## 7. Outputs

`results/features.csv`: `subject_id`, `pain_type`, every feature of section 5, the quality columns. Empty =
modality excluded by the audit, or fewer than 3 usable windows.

`results/feature_windows.csv`: `subject_id`, `modality` (eeg, bvp, eda), `start_s`, `end_s`, `usable`, the
quality measure of the window (`valid_frac`, `coverage`, `bad_frac`) and the window features. Used for quality
checks and for the figures of usable windows.

Merge with the pain variables: `pain_variables.csv` and `features.csv` on `subject_id`.

## 8. Quality checks in `Signal_Features.ipynb`

| Check | What to look for |
|---|---|
| A1 bad seconds per window | many rejected windows = restless participant or loose wristband |
| A2 eSense and relative band power per window | gaps, sudden jumps in one window (artefacts) |
| A3 HR diagnostics (`plot_hr_subject`) | accepted vs rejected beats, rejected windows |
| A4 EDA decomposition (`plot_eda_features`) | drops to zero (contact), plausibility of SCR peaks |
| A5 temperature features (`plot_temp_features`) | start-up warming, jumps |
| B2 usable windows (`plot_window_usability`) | participants with few usable windows per modality |
| B3 availability | sample size of every feature per pain type |
| B4 distributions and outliers (`describe_features`, `flag_outliers`) | skewness, extreme participants to inspect (not removed automatically) |
| B5 redundancy | feature pairs with \|ρ\| ≥ 0.8 |
| B6 uncertain recordings | why BVP windows were lost (poor pulse vs movement), HR availability per pain type, sensitivity with `min_coverage` = 0.5, review plots of one recording, documented decisions |

## 9. Parameters (`config_signals.yaml`, section `features`)

| Key | Value | Meaning |
|---|---|---|
| `trim_start_s` | 120 | seconds skipped at the start |
| `window_s` | 60 | window length |
| `max_bad_frac` | 0.2 | max. share of bad seconds in a usable E4 window |
| `min_windows` | 3 | min. usable windows for a feature value |
| `eeg_min_valid_frac` | 0.8 | min. share of valid seconds in a usable EEG window |
| `hr.ibi_min`, `hr.ibi_max` | 0.4, 1.5 s | plausible IBI range |
| `hr.rel_tol` | 0.3 | max. deviation from the window's median IBI |
| `hr.min_coverage` | 0.7 | min. share of the window covered by valid IBIs |
| `hr.succ_tol` | 0.2 | HRV only: max. change from the previous IBI |
| `bvp_edge_s` | 3 | peaks dropped near the ends |
| `eda_sigma_s` | 1.0 | EDA low-pass (Gaussian σ, s) |
| `eda_scr_min_amplitude` | 0.01 µS | min. amplitude of a counted SCR |
| `temp_range_c` | [25, 40] | valid skin temperature |
| `temp_sigma_s` | 2.0 | temperature smoothing (Gaussian σ, s) |
| `temp_max_jump_per_s` | 0.5 | max. temperature change per second |

## 10. Limitations

- One recording per participant at rest; features describe between-person differences only.
- Wrist PPG is sensitive to movement and contact; HR/HRV are missing for participants with few usable windows,
  and in the real data these losses were uneven between pain groups (most in Headache), so HR/HRV results for that
  group rest on fewer participants and the missingness may not be random (see notebook B6).
- Ultra-short (60-s) HRV; no frequency-domain HRV.
- Single-channel consumer EEG at 1 Hz with proprietary band powers and eSense values; no artefact rejection
  beyond eSense validity.
- Pulse amplitude and SCL depend on sensor contact and skin properties as well as on physiology.

## 11. Changes after the first run on the real data

| Change | Reason (observed in the real data) | Section |
|---|---|---|
| relative theta–gamma against the non-delta total | relative alpha was driven by delta (ρ ≈ −0.95) | 5.1 |
| successive-difference filter (20 %) for HRV | inflated RMSSD (median 75 ms, max. 186 ms) | 5.2 |
| SCR minimum amplitude 0.01 µS | many "SCRs" of a few thousandths of a µS | 5.3 |
| removed `hrv_pnn50`, `eeg_attention_high_pct`, `eeg_meditation_high_pct` | ρ = 0.95, 0.94, 0.96 with RMSSD / mean eSense | 5.1, 5.2 |

All changes are rules of signal quality decided before any correlation with pain was computed.

## 12. Literature supporting the methodological choices

Short quotations for the thesis text. Each was checked in the source (abstract or full text) given in the link.

| Choice | Source | What it says |
|---|---|---|
| E4: HR is the most robust BVP measure; HRV acceptable at rest only; wrist EDA ≠ finger EDA | Menghini et al. (2019) | "Mean HR measures showed the best accuracy over all conditions"; HRV accuracy was satisfactory in the seated rest condition, not during movement; wrist skin conductance did not resemble finger measurements. |
| ultra-short (60 s) RMSSD is acceptable, SDNN needs longer | Munoz et al. (2015) | "Even a single 10s (standard ECG) recording yields a valid RMSSD measurement", whereas SDNN needs at least 30 s. |
| 20 % successive-IBI rule | Kleiger et al. (1987), as described by Karey et al. (2019) | Kleiger et al. "used the criterion that the RR intervals were within 20% of the preceding RR interval as the first screening method". |
| artefacts strongly affect RMSSD | Peltola (2012) | "even a small number of edited intervals (<5%) can affect HR variability results". |
| SCR minimum amplitude 0.01–0.05 µS | EDA guidelines, after Dawson et al. (2017) | "Generally, values between 0.01-0.05µS s are used as a minimum amplitude". |
| NeuroSky validity; low-frequency problems | Rieiro et al. (2019) | the device "is noise-limited, but provides stable recordings even through long periods of time"; data of "adequate quality" apart from "a potential calibration error and spectral differences at low frequencies". |
| alpha/beta, gamma and theta as pain-related EEG measures | Hohn, May & Ploner (2019) | phasic pain suppresses alpha and beta oscillations; tonic pain intensity is encoded by prefrontal gamma; in chronic pain "a widespread slowing of neural oscillations and an increase of theta oscillations" — but these findings were "not consistently found". |
| pulse amplitude as a sympathetic (nociception-related) measure | Korhonen & Yli-Hankala (2009) | PPG reflects "skin vasomotion, which is controlled by the sympathetic nervous system"; "PPG amplitude response [has] been associated with nociception under general anaesthesia". |

## References

- NeuroSky. *MindSet Communications Protocol* (ASIC_EEG_POWER, eSense, POOR_SIGNAL).
- Empatica. *E4 wristband technical specifications and data format.*
- Makowski, D. et al. (2021). NeuroKit2: A Python toolbox for neurophysiological signal processing. *Behavior Research Methods*, 53, 1689–1696.
- Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology (1996). Heart rate variability: standards of measurement, physiological interpretation and clinical use. *Circulation*, 93, 1043–1065.
- Shaffer, F., & Ginsberg, J. P. (2017). An overview of heart rate variability metrics and norms. *Frontiers in Public Health*, 5, 258.
- Boucsein, W. (2012). *Electrodermal Activity* (2nd ed.). Springer.
- Boucsein, W. et al. (2012). Publication recommendations for electrodermal measurements. *Psychophysiology*, 49(8), 1017–1034.
- Dawson, M. E., Schell, A. M., & Filion, D. L. (2017). The electrodermal system. In *Handbook of Psychophysiology* (4th ed.). Cambridge University Press. Summary of the minimum-amplitude convention: https://edaguidelines.github.io/analysis/pda
- Hohn, V. D., May, E. S., & Ploner, M. (2019). From correlation towards causality: modulating brain rhythms of pain using transcranial alternating current stimulation. *Pain Reports*, 4(4), e723. https://pmc.ncbi.nlm.nih.gov/articles/PMC6727992
- Karey, E. et al. (2019). The use of percent change in RR interval for data exclusion in analyzing 24-h time domain heart rate variability in rodents. *Frontiers in Physiology*, 10, 693. https://doi.org/10.3389/fphys.2019.00693
- Kleiger, R. E., Miller, J. P., Bigger, J. T., & Moss, A. J. (1987). Decreased heart rate variability and its association with increased mortality after acute myocardial infarction. *American Journal of Cardiology*, 59(4), 256–262.
- Korhonen, I., & Yli-Hankala, A. (2009). Photoplethysmography and nociception. *Acta Anaesthesiologica Scandinavica*, 53(8), 975–985. https://doi.org/10.1111/j.1399-6576.2009.02026.x
- Menghini, L. et al. (2019). Stressing the accuracy: wrist-worn wearable sensor validation over different conditions. *Psychophysiology*, 56(11), e13441. https://doi.org/10.1111/psyp.13441
- Munoz, M. L. et al. (2015). Validity of (ultra-)short recordings for heart rate variability measurements. *PLoS One*, 10(9), e0138921. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4586373/
- Peltola, M. A. (2012). Role of editing of R–R intervals in the analysis of heart rate variability. *Frontiers in Physiology*, 3, 148. https://doi.org/10.3389/fphys.2012.00148
- Rieiro, H. et al. (2019). Validation of electroencephalographic recordings obtained with a consumer-grade, single dry electrode, low-cost device: a comparative study. *Sensors*, 19(12), 2808. https://doaj.org/article/ecdfd6ef07724cfd8843e4eaa9346edd
