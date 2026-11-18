PhysioPain — documentation
==========================

Code and methods of the thesis project on the **PhysioPain** dataset: is the pain people declare in a
questionnaire (McGill Pain Questionnaire) related to their physiological signals — single-channel EEG
(NeuroSky, 1 Hz) and the Empatica E4 wristband (pulse wave, skin conductance, skin temperature,
accelerometer)?

* :doc:`pipeline` — the seven steps, which code and which file belongs to each.
* :doc:`methods/index` — every formula and decision, step by step, with links to the functions.
* :doc:`api/index` — every module and function, generated from the code.
* :doc:`guides/methodology` and the other guides — the Markdown documents of ``docs/``.

.. toctree::
   :maxdepth: 2
   :caption: Overview

   pipeline

.. toctree::
   :maxdepth: 2
   :caption: Methods and formulas

   methods/index

.. toctree::
   :maxdepth: 2
   :caption: Code reference (API)

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Project documents

   guides/methodology
   guides/survey
   guides/features
   guides/covariates
   guides/analysis

.. toctree::
   :maxdepth: 1
   :caption: Bibliography

   references
