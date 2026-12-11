# Figures

All figures are drawn by `analysis/s09_figures.py` from the aggregated results in
this folder's parent. Redraw them with `python reproduce.py figures`.

**participant_flow.svg** — Selection of the analytic sample from the survey export, with the records
pooled for the multiple-imputation sensitivity analysis.

**hero_severity_axis.svg** — The 238 participants along the first principal
component (PC1) of the 22 standardised emotion-regulation dimensions, oriented so
that higher values mean more dysregulation (Spearman ρ with the DERS total =
0.92). Each dot is one participant, stacked in bins 0.25 units wide; colour
gives the K-Means profile (K = 2). The dashed line is the PC1 value that separates
the 103 highest scores from the rest; it reproduces all 238 K-Means assignments.
Drawn from bin counts only.

**null_models.svg** — (a) Silhouette of K = 2 in 10 000 simulated data sets with
no clusters: a multivariate normal with the observed mean and covariance
(Gaussian null) and a Gaussian copula with the observed rank correlations and
empirical margins (copula null). The vertical line is the observed silhouette.
Monte Carlo p = (b + 1)/(B + 1). (b) Observed silhouette minus the 95th
percentile of the copula null, by set of clustering dimensions (number of
dimensions in parentheses); filled markers, p < .05; open markers, p ≥ .05. The
three positive margins lie between 0.002 and 0.011 and are uncorrected for the
five comparisons.

**detectability.svg** — Simulated populations with the observed sample size,
correlation matrix and margins, containing two latent groups (43.3% / 56.7%)
separated by Mahalanobis distance d along PC1 (severity, level) or PC2
(pattern at equal severity, shape). Each point summarises 100 data sets, each
analysed exactly like the real one (K-Means, silhouette, copula null with 199
replicates). (a) Share with p < .05; bars, 95% Monte Carlo intervals; dotted
line, 5%. (b) Agreement between the true groups and the K-Means partition
(median ARI; band, interquartile range). The vertical line marks d = 2.62, the
apparent separation obtained when a single normal distribution is split at the
same proportion.

**cross_validation.svg** — Differences between models in out-of-sample
explained variance (ΔR²) and discrimination of the moderate-or-above DASS-21 band
(ΔAUC), from 5-fold cross-validation repeated 20 times with every step,
K-Means and PCA included, refitted within the training folds (n = 238). Bars are
95% corrected resampled t intervals (Nadeau & Bengio, 2003). Profile: K-Means
K = 2 indicator; PC1: first principal component; LESS-II factors: five factors
from an exploratory factor analysis in the same sample.

**profile_means.svg** — Mean standardised score of each profile on the 22
clustering dimensions, ordered by the rank-biserial difference between profiles
(lower-distress n = 135; higher-distress n = 103). DERS, Difficulties in Emotion
Regulation Scale; ERQ, Emotion Regulation Questionnaire; unlabelled dimensions
are LESS-II (Leahy Emotional Schema Scale II) subscales.
