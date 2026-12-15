Pipeline
========

The analysis runs in five steps. Each step reads the files written by the previous ones, so every
intermediate result can be inspected and the steps can be re-run separately.

.. list-table::
   :header-rows: 1
   :widths: 6 22 28 22 22

   * - Step
     - What
     - Code
     - Notebook
     - Output
   * - 1
     - data audit: completeness, quality, copies, exclusions
     - :mod:`audit` (``python -m audit``)
     - ``Audit_Results.ipynb``
     - ``results/audit/findings.csv``, ``subjects.csv``
   * - 2
     - pain variables from the McGill questionnaire
     - :mod:`survey.survey_analysis`, :mod:`survey.pain_variables`
     - ``Survey_Overview.ipynb``, ``Survey_Analysis.ipynb``
     - ``results/pain_variables.csv``
   * - 3
     - signal cleaning and feature extraction
     - :mod:`signals.signal_preprocessing`, :mod:`signals.windows`, :mod:`signals.feature_extraction`
     - ``Signal_Features.ipynb``, ``EDA_Signals.ipynb``, ``EDA_Settling.ipynb``
     - ``results/features.csv``, ``feature_windows.csv``
   * - 4
     - covariates (potential confounders)
     - :mod:`survey.covariates`
     - ``Covariates.ipynb``
     - ``results/covariates.csv``
   * - 5
     - statistical analysis of pain vs physiology
     - :mod:`analysis.association`, :mod:`analysis.models`, :mod:`analysis.plots`
     - ``Statistical_Analysis.ipynb``
     - ``results/analysis/*.csv``

Data flow
---------

.. code-block:: text

   raw survey (xlsx) ──► audit ──► subjects.csv (who is kept, per modality)
   raw EEG / E4 (csv, zip) ─┘            │
                                         ├──► pain_variables.csv  (step 2)
                                         ├──► features.csv        (step 3)
                                         └──► covariates.csv      (step 4)
                                                    │
                     pain_variables + features + covariates ──► results/analysis (step 5)

Static figures of the thesis are made by :mod:`thesis.figures` (``Thesis_Figures.ipynb``) from the
outputs above.

Principles
----------

* **One participant = one observation.** Signals are summarised per participant (median over
  60-s windows) because each participant gave one pain rating; windows are never treated as
  independent observations.
* **Raw signals only.** Features are computed from the measured signals, not from processed files
  of the dataset.
* **Rules before results.** All thresholds (``config/*.yaml``), the confirmatory hypotheses and the
  covariate sets were fixed before any pain–feature test.
* **Nothing is removed silently.** Every exclusion is a finding of the audit or a documented decision
  in a notebook.

Configuration files
-------------------

.. list-table::
   :header-rows: 1

   * - File
     - Content
     - Read by
   * - ``config/config_signals.yaml``
     - quality thresholds, audit checks, exclusions, feature parameters
     - :func:`utilis.dataset_loader.load_signals_config`
   * - ``config/config_survey.yaml``
     - survey columns, McGill mapping, Likert levels, covariate coding
     - :func:`utilis.dataset_loader.load_survey_config`
   * - ``config/config_analysis.yaml``
     - hypotheses, test families, bootstrap, sensitivity analyses
     - :func:`utilis.dataset_loader.load_stats_config`
