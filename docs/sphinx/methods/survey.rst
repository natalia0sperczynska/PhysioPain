Step 2 — Pain variables (McGill Pain Questionnaire)
===================================================

Scoring follows Melzack (1975). Code: :mod:`survey.survey_analysis` (scoring) and
:mod:`survey.pain_variables` (the analysis table).

Word groups and ranks
---------------------

The questionnaire has 20 word groups; in every group the participant may choose one word. The words of a
group are ordered by intensity, and the leading number of the answer is its **rank** :math:`r_g`
(:func:`survey.survey_analysis.extract_ranks`). An unanswered group has no rank.

Pain Rating Index — PRI(R)
--------------------------

Sum of the ranks of the chosen words, per category :math:`C` (sensory, affective, evaluative,
miscellaneous) and in total (:func:`survey.survey_analysis.calculate_pri_r`):

.. math::

   \mathrm{PRI}_C = \sum_{g \in C,\ g\ \text{answered}} r_g, \qquad
   \mathrm{PRI}_\text{Total} = \sum_{C} \mathrm{PRI}_C

Number of Words Chosen — NWC
----------------------------

.. math::

   \mathrm{NWC} = \#\{g : \text{group } g \text{ answered}\} \in [0, 20]

(:func:`survey.survey_analysis.calculate_nwc`).

Present Pain Intensity — PPI
----------------------------

Five Likert questions (*severe*, *bothersome*, *interference*, *unbearable*, *widespread*) are coded
0–4 (``ppi_levels`` in ``config_survey.yaml``; the paper uses 1–5 with the same order)
(:func:`survey.survey_analysis.calculate_ppi`):

.. math::

   \text{PPI\_Score} = \text{PPI}_\text{severe}, \qquad
   \text{PPI\_Composite} = \frac{1}{5}\sum_{i=1}^{5} \text{PPI}_i, \qquad
   \text{PPI\_Product} = \prod_{i=1}^{5} (\text{PPI}_i + 1)

``PPI_Composite`` is missing when any item is missing. Participants without pain skipped the intensity
questions; their unanswered items are set to the lowest level (0), otherwise the whole no-pain group
would drop out of every intensity correlation (:func:`survey.pain_variables.build_pain_table`).

.. _f-alpha:

Internal consistency — Cronbach's alpha
---------------------------------------

Whether the five PPI items measure the same thing (:func:`survey.survey_analysis.cronbach_alpha`):

.. math::

   \alpha = \frac{k}{k-1}\left(1 - \frac{\sum_{i=1}^{k}\sigma^2_i}{\sigma^2_{\text{total}}}\right)

:math:`k` = 5 items, :math:`\sigma^2_i` = variance of item :math:`i`, :math:`\sigma^2_\text{total}` =
variance of the sum of the items. :math:`\alpha > 0.7` acceptable, :math:`> 0.8` good.

Derived variables
-----------------

.. list-table::
   :header-rows: 1

   * - Variable
     - Definition
     - Role in step 5
   * - ``pain_group``
     - 1 if the pain category (dataset folder) is not "No pain"
     - primary binary
   * - ``PPI_Score``
     - severity now, 0–4
     - primary intensity
   * - ``PPI_Composite``
     - mean of the five items
     - secondary intensity
   * - ``PRI_Total``
     - McGill pain-quality index
     - pain quality (exploratory)
   * - ``pain_now``
     - 1 if ``PPI_Score`` :math:`\ge 1`
     - sensitivity analysis
   * - ``pain_type``
     - category of the dataset folder
     - pain types, Kruskal–Wallis (exploratory)
   * - ``NWC``
     - number of word groups chosen
     - canonical correlation only
