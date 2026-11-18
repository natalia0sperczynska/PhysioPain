Step 5 — Statistical analysis
=============================

Code: :mod:`analysis.association` (tests), :mod:`analysis.models` (models), :mod:`analysis.plots`.
Settings: ``config/config_analysis.yaml``. Libraries: pingouin, scikit-posthocs, statsmodels,
scikit-learn (see :doc:`../guides/analysis`).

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

Kruskal–Wallis test and effect size
-----------------------------------

Comparison of the four pain types (:func:`analysis.association.compare_pain_types`,
``pingouin.kruskal``). With :math:`N` participants in :math:`k` groups, rank sums :math:`R_g`:

.. math::

   H = \frac{12}{N(N+1)}\sum_{g=1}^{k}\frac{R_g^2}{n_g} - 3(N+1) \quad (\text{divided by the tie correction}),
   \qquad
   \eta^2_H = \frac{H - k + 1}{N - k}

:math:`H \sim \chi^2_{k-1}` under no difference. :math:`\eta^2_H` = share of the rank variance explained
by the pain type (0.01 small, 0.06 medium, 0.14 large); negative values (no effect) are reported as 0.

Dunn's post-hoc test
--------------------

Which pairs of groups differ (:func:`analysis.association.dunn_test`,
``scikit_posthocs.posthoc_dunn``):

.. math::

   z_{gh} = \frac{\bar R_g - \bar R_h}{\sqrt{\left(\frac{N(N+1)}{12} - \frac{\sum (t^3 - t)}{12(N-1)}\right)
            \left(\frac{1}{n_g} + \frac{1}{n_h}\right)}}

(:math:`t` = sizes of the groups of tied values). The 6 pairwise p-values are Holm-adjusted:
the :math:`i`-th smallest is multiplied by :math:`m - i + 1`, with monotonicity enforced.

Ordinal regression
------------------

Proportional-odds (cumulative logit) model (:func:`analysis.models.ordinal_model`, statsmodels
``OrderedModel``). For pain levels :math:`j`:

.. math::

   \log\frac{P(Y \le j)}{P(Y > j)} = \theta_j - \big(\beta\, x + \gamma^\top c\big)

with the feature :math:`x` and the covariates :math:`c` standardised (mean 0, SD 1). The result is

.. math::

   \text{OR} = e^{\beta}, \qquad \text{CI} = e^{\beta \pm 1.96\,\text{SE}(\beta)}

the factor by which the odds of a **higher** pain level change per 1 SD of the feature. Levels with
fewer than 5 participants are merged with a neighbour. **Proportional-odds check**: separate logistic
models for :math:`Y \ge 1, Y \ge 2, \dots`; similar odds ratios support the assumption that :math:`\beta`
is the same at every cut-point.

Canonical correlation (CCA)
---------------------------

:func:`analysis.models.cca_permutation`. Block :math:`X` = ranks of the six confirmatory features,
block :math:`Y` = ranks of ``PPI_Score``, ``PPI_Composite``, ``PRI_Total``, ``NWC``:

.. math::

   r_1 = \max_{a, b}\ \operatorname{corr}(Xa,\ Yb)

(scikit-learn ``CCA``). **Permutation test**: the rows of :math:`Y` are shuffled between participants
:math:`B = 2000` times, which destroys any real association, and :math:`r_1` is recomputed:

.. math::

   p = \frac{1 + \#\{b : r_1^{(b)} \ge r_1\}}{1 + B}

**Loadings** = :math:`\operatorname{corr}(X_j, Xa)` and :math:`\operatorname{corr}(Y_j, Yb)`: which
variables carry the shared dimension.

Moderation by pain type
-----------------------

:func:`analysis.models.moderation`, pain groups only, ranks of the variables, OLS:

.. math::

   \text{full:}\ R(y) = \beta_0 + \beta_1 R(x) + \sum_t \gamma_t D_t + \sum_t \delta_t D_t R(x) + \varepsilon,
   \qquad
   \text{reduced: without } \delta_t

:math:`D_t` = pain-type dummies. :math:`F`-test of the reduced against the full model: does the slope
of the feature differ between the pain types?
