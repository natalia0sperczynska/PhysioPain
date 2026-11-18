Step 3a — Signal cleaning
=========================

Every filter works on one recording at a time (never across two participants). Code:
:mod:`signals.signal_preprocessing`. Values from ``config_signals.yaml`` → ``features``.

Gaussian smoothing
------------------

Used for EDA and skin temperature (:func:`signals.signal_preprocessing.gaussian_filter_df`):

.. math::

   y_t = \sum_{\tau} x_{t-\tau}\, G(\tau), \qquad
   G(\tau) = \frac{e^{-\tau^2 / 2\sigma^2}}{\sum_{u} e^{-u^2 / 2\sigma^2}}

:math:`\sigma` is given in seconds and converted to samples, :math:`\sigma_\text{samples} = \sigma_\text{s}\cdot f_s`.
Missing values are bridged by linear interpolation for the filtering only and stay missing afterwards.
A Gaussian kernel is a low-pass filter without overshoot, so it does not create artificial peaks.

EDA (4 Hz)
----------

:func:`signals.signal_preprocessing.eda_filter`

1. values outside the E4 range :math:`[0.01, 100]` µS → missing;
2. Gaussian low-pass, :math:`\sigma = 1` s.

NeuroKit2 skips its own cleaning filter at 4 Hz, so this smoothing is the only low-pass step. The
decomposition into tonic and phasic parts is described in :ref:`f-eda`.

Skin temperature (4 Hz)
-----------------------

:func:`signals.signal_preprocessing.temp_filter`

1. values outside :math:`[25, 40]` °C → missing (watch off the wrist);
2. jumps faster than physiology → missing (contact loss):

   .. math:: |T_i - T_{i-1}|\cdot f_s > 0.5\ ^\circ\text{C/s}

3. Gaussian smoothing, :math:`\sigma = 2` s (the sensor resolution is 0.02 °C, so the raw signal is
   stepped).

BVP — band-pass filter and pulse peaks (64 Hz)
----------------------------------------------

:func:`signals.signal_preprocessing.bvp_filter_and_peaks`

**Filter.** Chebyshev type II band-pass, design order 4, pass band 0.5–5 Hz (30–300 bpm), stop-band
attenuation 20 dB, applied forwards and backwards (``scipy.signal.sosfiltfilt``):

.. math::

   y = \operatorname{filtfilt}\big(H_\text{Cheby2}(0.5\text{–}5\ \text{Hz}),\ x\big)

Forward–backward filtering has zero phase shift, so the peaks stay at their true time. Chebyshev II is
flat in the pass band and recommended for PPG (Liang et al., 2018).

**Peaks.** ``neurokit2.ppg_peaks`` with its default method (Elgendi et al., 2013): two moving averages
of the squared signal, a short one over a systolic peak (≈ 111 ms) and a long one over a beat
(≈ 667 ms); blocks where the short average exceeds the long one contain a beat, and the maximum of
each block is the peak.

**Edges.** Peaks in the first and last 3 s (filter transient) and peaks inside gaps are dropped.

EEG eSense (1 Hz)
-----------------

:func:`signals.signal_preprocessing.esense_filter`: Attention and Meditation outside :math:`[1, 100]`
→ missing (0 = no reliable value). Band powers are not filtered: features are medians over windows,
which are robust to single-second spikes.
