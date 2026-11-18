Step 1 — Data audit
===================

The audit checks every raw file before any analysis and writes one row per detected problem
(``findings.csv``) and one row per participant (``subjects.csv``). Code: :mod:`audit`.

Severity levels
---------------

.. list-table::
   :header-rows: 1

   * - Level
     - Meaning
   * - ERROR
     - data unusable without a decision (e.g. a copied recording, impossible values)
   * - WARN
     - to be checked by a person (e.g. a long frozen run, a short recording)
   * - INFO
     - a documented property that needs no action (e.g. the known duplicated last timestamp)

Survey and files
----------------

* IDs are normalised to ``S###`` (:func:`audit.survey.normalize_id`); duplicated IDs and participants
  with identical answers to every question are detected by hashing each row of answers
  (:func:`audit.survey.check_survey`).
* Every file gets an md5 hash of its content (:func:`audit.inventory.content_hash`); two participants
  with the same hash share the same file (:func:`audit.inventory.check_files`).
* IDs are compared across the survey, the EEG and the watch files (:func:`audit.inventory.check_ids`).

EEG recording (NeuroSky, 1 Hz)
------------------------------

Missing seconds are missing rows, so coverage comes from the ``time`` column
(:func:`audit.recordings.check_eeg`):

.. math::

   \text{missing \%} = 100\left(1 - \frac{N_\text{observed seconds}}{t_\text{last} - t_\text{first} + 1}\right)

**Valid eSense second** (:func:`audit.recordings.esense_valid`). The files have no ``POOR_SIGNAL``
value. Following the NeuroSky protocol, 0 means that no reliable value could be computed, and eSense
stops updating while the contact is poor. A second :math:`s` is valid when

.. math::

   A_s > 0 \;\wedge\; M_s > 0 \;\wedge\; \text{run}(A_s, M_s) < 5\ \text{s}

where :math:`A, M` are Attention and Meditation and :math:`\text{run}` is the length of the run of
identical consecutive pairs containing :math:`s` (:func:`audit.recordings.run_lengths`).

Value checks: band powers are 3-byte unsigned integers, so :math:`0 \le P \le 2^{24}-1 = 16\,777\,215`;
eSense :math:`\in [0, 100]`; ``totPwr`` must equal the sum of the eight bands.

E4 recording
------------

Each sensor file starts with the start time (Unix) and the sampling rate; the checks compare them with
the expected rates (ACC 32 Hz, BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz) and between sensors
(:func:`audit.recordings.check_watch`). On a 1-s grid three problems are marked:

.. list-table::
   :header-rows: 1

   * - Problem
     - Rule (one second)
     - Function
   * - movement
     - SD of the acceleration magnitude > 0.05 g (see :ref:`f-motion`)
     - :func:`signals.windows.motion_seconds`
   * - no EDA contact
     - any EDA sample < 0.01 µS (lower limit of the E4 range)
     - :func:`signals.windows.below_seconds`
   * - watch off the wrist
     - any temperature sample outside 20–45 °C
     - :func:`signals.windows.per_second`

.. math::

   \text{clean minutes} = \frac{1}{60}\,\#\{s : \neg\text{motion}(s) \wedge \neg\text{no\_contact}(s) \wedge \neg\text{off\_wrist}(s)\}

Frozen runs and identical columns
---------------------------------

A **frozen run** is a run of identical consecutive values of at least 60 s
(:func:`audit.recordings.check_columns`); for slowly changing or quantised signals (temperature,
accelerometer) it is only INFO. Two columns with identical values are an ERROR.

Copies between participants
---------------------------

:func:`audit.copies.find_copies` runs three tests on every signal column:

1. **Exact copy** — the whole column is identical (hash of the array).
2. **Partial copy / repeated segment** — every window of :math:`k = 30` consecutive samples gets a
   hash; equal hashes of two participants at a constant offset :math:`\Delta` form a shared segment.

   .. math::

      \text{coverage}(a, b) = \frac{\#\{\text{shared windows at the most frequent } \Delta\}}
                                   {\min(W_a, W_b)}

   :math:`W` = number of informative windows of a recording (flat windows and windows occurring in more
   than 10 participants are skipped). Coverage :math:`\ge 0.10` is reported, :math:`\ge 0.50` is an
   ERROR, as is a match in two or more columns at once. The same within one recording at another
   place is a **repeated segment** (a looped recording).
3. **Near copy** — Pearson correlation of the sample-to-sample differences
   :math:`r(\Delta x_a, \Delta x_b) \ge 0.999` (a rescaled copy or one with added noise).

Exclusions
----------

:func:`audit.exclusions.add_exclusions` decides, per modality, who is excluded. A participant with good
EEG and a bad watch recording stays in the EEG analyses.

.. list-table::
   :header-rows: 1

   * - Excluded from
     - Rule
   * - all analyses
     - whole recording identical to another participant's (detected by the audit, never hard-coded);
       not in the survey; age above 35; manual decision (``exclusions.manual`` in ``config_signals.yaml``)
   * - EEG
     - no file or unreadable; fewer than 5 min of valid eSense; more than 20 % missing seconds
   * - watch
     - no file or unreadable; fewer than 5 min of clean signal

Any other ERROR does not exclude anybody: it sets ``needs_review`` for participants who still take
part in at least one analysis:

.. math::

   \text{needs\_review} = (n_\text{ERROR} > 0) \wedge \neg(\text{exclude\_eeg} \wedge \text{exclude\_watch})
