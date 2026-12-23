"""Phase 5: statistical analysis and hypothesis testing.

* :mod:`~risklens.statistics.descriptive`: summary statistics, conditional default
  rates with Wilson intervals, quantile default rates, Pearson/Spearman correlations.
* :mod:`~risklens.statistics.hypothesis`: Welch t, Mann-Whitney U, chi-square,
  two-proportion z, trend and Cochran-Mantel-Haenszel tests, each with effect sizes,
  confidence intervals and assumption checks; Holm / Benjamini-Hochberg correction.
* :mod:`~risklens.statistics.inference`: logistic regression for inference (adjusted
  odds ratios, clustered standard errors, VIF/GVIF, marginal effects).
* :mod:`~risklens.statistics.research`: the seven research questions, run on the
  training split only.
"""
