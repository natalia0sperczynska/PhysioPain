Step 4 — Covariates
===================

Code: :mod:`survey.covariates`. Coding: ``config_survey.yaml`` → ``covariates``.

Coding
------

Every survey answer is mapped to a number by the config (:func:`survey.covariates.encode_survey`);
an answer that is not listed becomes missing and is reported, so a changed wording is never coded
silently. Examples:

.. list-table::
   :header-rows: 1

   * - Covariate
     - Coding
   * - ``stress``
     - Low 0, Medium 1, High 2
   * - ``female``
     - Male 0, Female 1
   * - ``sleep_before_h``
     - middle of the answer interval: 0, 3.5, 5.5, 7.5, 9.5 h
   * - ``smoked_before``
     - No 0, Yes 1
   * - ``session_hour``
     - local start hour of the E4 recording (below)
   * - ``acc_motion_pct``
     - % of seconds with movement (:doc:`features`)

**Session hour** (:func:`survey.covariates.session_hour`). The E4 header stores the start as Unix time
(UTC); the sessions took place in Istanbul (UTC+3 all year):

.. math::

   h = \big(\text{UTC time} + 3\ \text{h}\big)_\text{hour} + \frac{\text{minute}}{60}

The EEG files hold only seconds from the start, so participants without an E4 recording have no session
time; it is replaced by the sample median (flag ``session_hour_imputed``).

Sets
----

:func:`survey.covariates.covariate_sets`

.. list-table::
   :header-rows: 1

   * - Set
     - Covariates
     - Use
   * - ``primary``
     - stress, female, sleep_before_h, smoked_before, session_hour
     - adjustment of EEG features
   * - ``primary_watch``
     - ``primary`` + acc_motion_pct
     - adjustment of E4 features
   * - ``secondary``
     - water_before, exercise, medication, negative_mood, sleep_problems, smoker
     - described only; ``water_before`` added to the EDA features in a sensitivity analysis
   * - ``descriptive``
     - age, alcohol_before, worked_during_test
     - sample description only

Description and checks
----------------------

* by pain group (:func:`survey.covariates.describe_by_group`): binary covariates as :math:`n` (%),
  others as median [Q1–Q3]; test across the groups: chi-square for binary, Kruskal–Wallis
  (:ref:`f-kw`) otherwise;
* associations with the pain variables, the features and each other: Spearman :math:`\rho`
  (:func:`survey.covariates.spearman_table`, :ref:`f-spearman`);
* adjustment: partial Spearman correlation (:ref:`f-partial`).

Rule of thumb for the number of covariates :math:`k`: at least about 10 participants per covariate,

.. math::

   \frac{n_\text{complete cases}}{k} \ge 10

because each covariate removes one degree of freedom, :math:`\text{df} = n - 2 - k`.
