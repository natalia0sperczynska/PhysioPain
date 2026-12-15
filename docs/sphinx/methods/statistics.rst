Step 5 — Statistical analysis
=============================

Code: :mod:`analysis.association` (tests), :mod:`analysis.models` (models), :mod:`analysis.plots`.
Settings: ``config/config_analysis.yaml``. Libraries: pingouin, scikit-posthocs, SciPy,
scikit-learn (see :doc:`../guides/analysis`). Notebook: ``notebooks/Statistical_Analysis.ipynb``.

Families of tests
-----------------

.. list-table::
   :header-rows: 1

   * - Family
     - Pairs
     - Tests
   * - confirmatory
     - 6 features (HR, RMSSD, SCL, SCR/min, pulse amplitude, relative alpha) × ``pain_group``, ``PPI_Score``
     - 12
   * - exploratory
     - all other features × ``pain_group``, ``PPI_Score``, ``PPI_Composite``, ``PRI_Total``
     - 56
   * - sensitivity
     - the confirmatory family with current pain, in women only, with ``water_before`` for EDA
     - 6 + 12 + 4
   * - pain types
     - 17 tested features × the four pain categories (Kruskal–Wallis)
     - 17
   * - combinations
     - the :math:`2^6 - 1 = 63` subsets of the confirmatory features × ``pain_group``, ``PPI_Score``
     - 63 + 63

The exploratory family covers every feature except ``acc_motion_pct`` (a covariate) and
``eeg_theta_beta`` (computed, but redundant with relative theta and beta, :math:`\rho = -0.92`):
:math:`17 \times 4 - 12 = 56` tests.

Every pair is tested **unadjusted** and **adjusted** for the covariates
(:func:`analysis.association.test_pair`).

.. _f-spearman:

Spearman correlation
--------------------

For an ordinal pain variable (``PPI_Score``, ``PPI_Composite``, ``PRI_Total``). Values are replaced by
their ranks :math:`R` (ties get the mean rank) and the Pearson correlation of the ranks is computed:

.. math::

   \rho = \frac{\sum_i (R(x_i) - \bar R_x)(R(y_i) - \bar R_y)}
               {\sqrt{\sum_i (R(x_i) - \bar R_x)^2 \sum_i (R(y_i) - \bar R_y)^2}},
   \qquad
   t = \rho\sqrt{\frac{n-2}{1-\rho^2}} \sim t_{n-2}

:math:`\rho \in [-1, 1]`; it measures a **monotonic** association and is robust to outliers and skewed
distributions. ``pingouin.corr(method="spearman")``.

Mann–Whitney U test
-------------------

For the binary pain variable (pain vs no pain). With :math:`R_1` = sum of the ranks of the
:math:`n_1` participants with pain in the pooled sample:

.. math::

   U_1 = R_1 - \frac{n_1(n_1+1)}{2},
   \qquad
   z = \frac{U_1 - n_1 n_0 / 2}{\sigma_U}

with the tie-corrected standard deviation :math:`\sigma_U`; two-sided p-value.
``pingouin.mwu``.

.. _f-cliff:

Cliff's delta
-------------

Effect size of the group comparison (:func:`analysis.association.cliffs_delta`):

.. math::

   \delta = \frac{1}{n_1 n_0}\sum_{i=1}^{n_1}\sum_{j=1}^{n_0}\operatorname{sign}(x_{1i} - x_{0j})
          = P(X_1 > X_0) - P(X_1 < X_0) = \frac{2U_1}{n_1 n_0} - 1

:math:`\delta = 0.3` means: a randomly chosen participant with pain has a higher value than a randomly
chosen one without pain 30 percentage points more often than a lower one. Approximate thresholds:
0.15 small, 0.33 medium, 0.47 large (Romano et al., 2006).

.. _f-partial:

Partial Spearman correlation (adjustment)
-----------------------------------------

Association of :math:`x` (feature) and :math:`y` (pain) among participants with the same covariate
values (:func:`survey.covariates.partial_spearman`, ``pingouin.partial_corr(method="spearman")``):

1. all variables → ranks; :math:`Z` = intercept + ranks of the :math:`k` covariates;
2. remove from both ranks what the covariates predict (least squares):

   .. math::

      e_x = R(x) - Z\hat\beta_x, \qquad e_y = R(y) - Z\hat\beta_y,
      \qquad \hat\beta = (Z^\top Z)^{-1} Z^\top R

3. correlate the residuals:

   .. math::

      \rho_{xy\cdot Z} = \operatorname{corr}(e_x, e_y), \qquad
      t = \rho_{xy\cdot Z}\sqrt{\frac{n-2-k}{1-\rho_{xy\cdot Z}^2}} \sim t_{n-2-k}

Complete cases only. EEG features: :math:`k = 5`; E4 features: :math:`k = 6`.

.. _f-boot:

Bootstrap confidence intervals
------------------------------

Own vectorised code (:func:`analysis.association.boot_spearman`,
:func:`analysis.association.boot_cliffs_delta`, :func:`analysis.association.boot_partial`):

1. draw :math:`B = 5000` samples of the :math:`n` participants **with replacement**
   (for group comparisons: separately within each group, so that the group sizes stay fixed);
2. compute the effect :math:`\hat\theta^{*}_b` in each sample (for the adjusted effect the covariate
   regression is re-fitted in each sample);
3. the 95 % percentile interval:

.. math::

   \text{CI}_{95\%} = \big[\,\hat\theta^{*}_{(2.5\%)},\ \hat\theta^{*}_{(97.5\%)}\,\big]

The interval is the range of effect values compatible with the data: if the study were repeated many
times, about 95 % of such intervals would contain the true effect. An interval that does not contain 0
corresponds to a significant effect at about the 5 % level; its width shows the precision. Fixed seed
(2026), so results are reproducible.

.. _f-fdr:

False discovery rate (Benjamini–Hochberg)
-----------------------------------------

Within each family of :math:`m` tests, with ordered p-values :math:`p_{(1)} \le \dots \le p_{(m)}`
(``pingouin.multicomp(method="fdr_bh")``):

.. math::

   q_{(i)} = \min_{j \ge i}\ \min\!\Big(1,\ \frac{m}{j}\,p_{(j)}\Big)

A result is significant when :math:`q < 0.05`; among all results declared significant, at most about
5 % are expected to be false. Families are corrected separately, so the 56 exploratory tests do not
dilute the 12 confirmatory ones.

.. _f-kw:

Kruskal–Wallis test
-------------------

Comparison of the four pain types (:func:`analysis.association.compare_pain_types`,
``pingouin.kruskal``). With :math:`N` participants in :math:`k` groups, rank sums :math:`R_g`:

.. math::

   H = \frac{12}{N(N+1)}\sum_{g=1}^{k}\frac{R_g^2}{n_g} - 3(N+1) \quad (\text{divided by the tie correction})

:math:`H \sim \chi^2_{k-1}` under no difference. Groups with fewer than 5 participants are left out. The
q-values are computed across the 17 tested features. The comparisons are exploratory, because the menstrual
group has only 8–11 participants, depending on the feature.

Dunn's post-hoc test
--------------------

Which pairs of groups differ, for features with a Kruskal–Wallis :math:`p < 0.05`
(:func:`analysis.association.dunn_test`, ``scikit_posthocs.posthoc_dunn``):

.. math::

   z_{gh} = \frac{\bar R_g - \bar R_h}{\sqrt{\left(\frac{N(N+1)}{12} - \frac{\sum (t^3 - t)}{12(N-1)}\right)
            \left(\frac{1}{n_g} + \frac{1}{n_h}\right)}}

(:math:`t` = sizes of the groups of tied values). The 6 pairwise p-values are Holm-adjusted:
the :math:`i`-th smallest is multiplied by :math:`m - i + 1`, with monotonicity enforced.


Combinations of the confirmatory features
-----------------------------------------

:func:`analysis.models.feature_combinations`. Every feature is standardised and multiplied by its
expected direction with pain (:math:`s_f = \pm 1`, ``confirmatory.hypotheses`` in the config), and the
combination of a subset :math:`S` is the mean

.. math::

   c_i(S) = \frac{1}{|S|}\sum_{f \in S} s_f\,\frac{x_{if} - \bar x_f}{\mathrm{SD}_f}

so that features expected to change in opposite directions add up instead of cancelling out. All
:math:`2^6 - 1 = 63` subsets are tested against ``pain_group`` (Cliff's :math:`\delta`, Mann–Whitney U)
and ``PPI_Score`` (Spearman :math:`\rho`); a positive effect means a change in the expected direction.
The FDR is controlled across the 63 subsets. A participant needs every feature of the subset; the subset
of all six features is complete for 58 participants.

Canonical correlation (CCA)
---------------------------

:func:`analysis.models.cca_permutation`. Block :math:`X` = ranks of the six confirmatory features,
block :math:`Y` = ranks of ``PPI_Score``, ``PPI_Composite``, ``PRI_Total``, ``NWC``:

.. math::

   r_1 = \max_{a, b}\ \operatorname{corr}(Xa,\ Yb)

(scikit-learn ``CCA``). CCA fits its weights to the data, so :math:`r_1` is high even without any
association. **Permutation test**: the rows of :math:`Y` are shuffled between participants
:math:`B = 2000` times, which destroys any real association, and :math:`r_1` is recomputed:

.. math::

   p = \frac{1 + \#\{b : r_1^{(b)} \ge r_1\}}{1 + B}

The 95th percentile of the shuffled values is the chance level. **Loadings** =
:math:`\operatorname{corr}(X_j, Xa)` and :math:`\operatorname{corr}(Y_j, Yb)`: which variables carry the
shared dimension.

PERMANOVA
---------

:func:`analysis.models.permanova` (Anderson, 2001): does the whole feature profile differ between groups?
Every feature is rank-transformed and standardised, :math:`d_{ij}` is the Euclidean distance between
participants :math:`i` and :math:`j`, and with :math:`a` groups and :math:`n` participants

.. math::

   SS_T = \frac{1}{n}\sum_{i<j} d_{ij}^2, \qquad
   SS_W = \sum_{g}\frac{1}{n_g}\sum_{i<j \in g} d_{ij}^2, \qquad
   F = \frac{(SS_T - SS_W)/(a-1)}{SS_W/(n-a)}

The pseudo-:math:`F` has no known distribution, so its p-value comes from :math:`B = 2000` shuffles of
the group labels, as for CCA. Feature sets: the five wristband features (:math:`n = 66`) and all six
confirmatory features (:math:`n = 58`); groupings: ``pain_group`` and ``pain_type``
(:func:`analysis.models.permanova_table`).

Sensitivity analyses
--------------------

:func:`analysis.association.sensitivity` repeats the confirmatory family (``sensitivity`` in the config):

* ``pain_now`` (current pain, ``PPI_Score`` :math:`\ge 1`) instead of ``pain_group``;
* women only, with ``female`` removed from the covariates (the menstrual group consists of women only);
* ``water_before`` added to the covariates of ``eda_scl`` and ``eda_scr_per_min`` (hydration can affect
  skin conductance).

The settling period of the skin conductance level is checked separately in
``notebooks/EDA_Settling.ipynb``: the participants' level is computed with a 2-, 5- and 8-minute cut-off
and the rankings are compared with Spearman :math:`\rho`. The tests use ranks, so an unchanged ranking
means unchanged results.
