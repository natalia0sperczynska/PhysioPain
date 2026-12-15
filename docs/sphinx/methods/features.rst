Step 3b — Features
==================

Every feature is first computed in 60-s windows and then summarised as **one value per participant**.
Code: :mod:`signals.windows`, :mod:`signals.feature_extraction`.

Windows
-------

:func:`signals.windows.make_windows`: the first :math:`t_0 = 120` s are skipped (settling of the
sensors and of the participant), the rest is cut into non-overlapping windows

.. math::

   w_m = [\,t_0 + m L,\ t_0 + (m+1) L\,), \qquad L = 60\ \text{s}, \quad m = 0, 1, \dots

and an incomplete last window is dropped. Whether 120 s is long enough for the skin conductance level is
checked in ``notebooks/EDA_Settling.ipynb`` (see :doc:`statistics`, *Sensitivity analyses*).

Bad seconds and usable windows
------------------------------

.. _f-motion:

Movement
^^^^^^^^

:func:`signals.windows.motion_seconds`. The E4 accelerometer stores each axis in units
of 1/64 g. For every sample :math:`i`

.. math::

   |a|_i = \frac{\sqrt{x_i^2 + y_i^2 + z_i^2}}{64}\ [\text{g}],
   \qquad
   \text{motion}(s) = \operatorname{SD}\big(|a|_i : i \in s\big) > 0.05\ \text{g}

At rest :math:`|a| \approx 1` g (gravity) whatever the orientation of the wrist, so a rotated but still
hand is not movement; only changes of acceleration within the second count. 0.05 g is about three
steps of the sensor resolution (1/64 g ≈ 0.016 g).

Bad fraction and participant value
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Bad fraction of a window (:func:`signals.windows.bad_fraction`):

.. math::

   b(w) = \frac{\#\{s \in w : s\ \text{bad}\}}{L}

Participant value (``_summary`` in :mod:`signals.feature_extraction`):

.. math::

   F_\text{participant} =
   \begin{cases}
     \operatorname{median}\{F(w) : w\ \text{usable}\} & \text{if at least 3 windows are usable}\\
     \text{missing} & \text{otherwise}
   \end{cases}

The median rather than the mean, because single windows with residual artefacts would pull a mean.

.. list-table:: When is a window usable?
   :header-rows: 1

   * - Modality
     - Usable when
   * - EEG
     - at least 80 % of its seconds have valid eSense (see :doc:`audit`)
   * - BVP (HR, HRV, amplitude)
     - valid IBIs cover at least 70 % of the window **and** :math:`b(w) \le 0.2` (movement)
   * - EDA
     - :math:`b(w) \le 0.2` (movement or no electrode contact)
   * - temperature
     - no windows: one mean and one slope over the whole recording after 120 s

.. _f-hr:

Heart rate
----------

:func:`signals.feature_extraction.hr_from_peaks`. With pulse peaks at times :math:`t_j`:

.. math::

   \IBI_j = t_{j+1} - t_j

An IBI is **valid** when it is physiologically possible and close to the typical beat of the window:

.. math::

   0.4\ \text{s} \le \IBI_j \le 1.5\ \text{s}
   \quad\wedge\quad
   |\IBI_j - \widetilde{\IBI}| \le 0.3\,\widetilde{\IBI}

(:math:`\widetilde{\IBI}` = median of the IBIs within the physiological range; 0.4–1.5 s = 40–150 bpm).
Coverage and heart rate:

.. math::

   \text{coverage} = \frac{\sum_{j\ \text{valid}} \IBI_j}{L} \ge 0.7,
   \qquad
   \text{HR} = \frac{60}{\overline{\IBI}_\text{valid}}\ [\text{bpm}]

Coverage is a share of **time**, not of the number of beats: a window with a few valid beats and long
gaps is rejected.

.. _f-hrv:

Heart-rate variability
----------------------

:func:`signals.feature_extraction.hrv_from_ibi`. For HRV an IBI must in addition differ by at most
20 % from the previous one (Kleiger et al., 1987):

.. math::

   |\IBI_j - \IBI_{j-1}| \le 0.2\,\IBI_{j-1}

A missed or an extra beat produces a too-long / too-short pair that can still pass the ±30 % rule but
creates one huge successive difference. The rule is used for HRV only, so it never makes a window
unusable.

.. math::

   \mathrm{RMSSD} = \sqrt{\frac{1}{M}\sum_{j} \big(\IBI_{j+1} - \IBI_{j}\big)^2}\ [\text{ms}],
   \qquad
   \mathrm{SDNN} = \sqrt{\frac{1}{N-1}\sum_{j} \big(\IBI_j - \overline{\IBI}\big)^2}\ [\text{ms}]

RMSSD uses only the :math:`M` pairs of **adjacent** valid IBIs. It reflects fast, beat-to-beat changes
of the heart period, which are driven by the vagus nerve (parasympathetic activity); it is reliable in
recordings as short as 10–60 s (Munoz et al., 2015). SDNN reflects the overall variability and needs
longer recordings (exploratory).

.. _f-bvp-amp:

Pulse amplitude
---------------

:func:`signals.feature_extraction.pulse_amplitudes`. For each beat of the filtered BVP :math:`s`:

.. math::

   A_j = s(p_j) - \min_{p_{j-1} \le i < p_j} s(i)

window value = median of :math:`A_j` of the beats ending in the window. Sympathetic vasoconstriction
of the skin reduces the pulse amplitude (Korhonen & Yli-Hankala, 2009); the unit is arbitrary and
depends on how tightly the watch is worn.

.. _f-eda:

Electrodermal activity
----------------------

:func:`signals.feature_extraction.eda_feature_extraction` (``neurokit2.eda_process``, method
``neurokit``):

* **decomposition**: tonic = Butterworth low-pass 0.05 Hz, phasic = high-pass 0.05 Hz of the cleaned
  EDA (the "high-pass" method of Biopac AcqKnowledge);
* **SCR peaks**: local maxima of the phasic signal higher than 10 % of the largest one; amplitude =
  peak minus the value at the onset;
* **counted SCR**: amplitude :math:`\ge 0.01` µS (Boucsein et al., 2012; Dawson et al., 2017).

:func:`signals.feature_extraction.eda_window_features`:

.. math::

   \text{SCL}(w) = \overline{\text{tonic}}(w), \qquad
   \text{SCL} = \operatorname{median}_{w\ \text{usable}} \text{SCL}(w)

.. math::

   \text{SCR/min} = \frac{\sum_{w\ \text{usable}} n_\text{SCR}(w)}{N_\text{usable}\cdot L/60},
   \qquad
   \text{SCR amplitude} = \operatorname{median}\{A_\text{SCR}\ \text{in usable windows}\}

SCRs are pooled over the usable windows (rather than taking a median of per-window rates) because one
minute contains only a few responses.

Skin temperature
----------------

:func:`signals.feature_extraction.temp_features`, over the cleaned signal after 120 s:

.. math::

   \bar T = \frac{1}{n}\sum_i T_i, \qquad
   \text{slope} = \hat\beta_1 \ \text{of}\ T_i = \beta_0 + \beta_1 \frac{t_i}{60} + \varepsilon_i\ \ [^\circ\text{C/min}]

(least-squares line, ``numpy.polyfit``).

EEG (NeuroSky)
--------------

:func:`signals.feature_extraction.eeg_window_features`. NeuroSky bands: delta 0.5–2.75 Hz, theta
3.5–6.75, low/high alpha 7.5–9.25 / 10–11.75, low/high beta 13–16.75 / 18–29.75, low/mid gamma
31–39.75 / 41–49.75 Hz. Alpha, beta and gamma are the sums of their two bands. For each valid second
:math:`s` (valid eSense):

.. math::

   P_\text{nd}(s) = P_\theta + P_\alpha + P_\beta + P_\gamma, \qquad
   P_\text{all}(s) = P_\delta + P_\text{nd}(s)

.. math::

   \text{rel}_b(w) = \operatorname{median}_{s \in w}\frac{P_b(s)}{P_\text{nd}(s)}\quad (b = \theta, \alpha, \beta, \gamma),
   \qquad
   \text{rel}_\delta(w) = \operatorname{median}_{s \in w}\frac{P_\delta(s)}{P_\text{all}(s)}

Delta is left out of the denominator because at a frontal dry electrode it is dominated by eye blinks
and movement (Rieiro et al., 2019); otherwise every relative power would mirror the amount of
artefact. Ratios and eSense:

.. math::

   \frac{\alpha}{\beta}(w) = \frac{\operatorname{median}_{s} P_\alpha}{\operatorname{median}_{s} P_\beta},
   \qquad
   \text{Attention}(w) = \overline{A_s}, \quad \text{Meditation}(w) = \overline{M_s}

Movement covariate
------------------

.. math::

   \text{acc\_motion\_pct} = 100\cdot\frac{\#\{s \ge 120 : \text{motion}(s)\}}{\#\{s \ge 120\}}

Summary of the features
-----------------------

.. list-table::
   :header-rows: 1

   * - Feature
     - Unit
     - Role
   * - ``hr_mean``, ``hrv_rmssd``, ``eda_scl``, ``eda_scr_per_min``, ``bvp_amplitude``, ``eeg_rel_alpha``
     - bpm, ms, µS, 1/min, a.u., share
     - confirmatory (hypotheses, step 5)
   * - ``hrv_sdnn``, ``eda_scr_amplitude``, ``temp_mean``, ``temp_slope``, ``eeg_rel_delta``,
       ``eeg_rel_theta``, ``eeg_rel_beta``, ``eeg_rel_gamma``, ``eeg_alpha_beta``, ``eeg_attention``,
       ``eeg_meditation``
     - ms, µS, °C, °C/min, share, ratio, 0–100
     - exploratory
   * - ``eeg_theta_beta``
     - ratio
     - computed, not tested (redundant with relative theta and beta)
   * - ``acc_motion_pct``
     - %
     - covariate
