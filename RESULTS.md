# Era-cutoff experiment: results note (CPU phase, arXiv abstracts, bag-of-words detector)

**Read this first.** A positive result here shows that this training recipe can create the bias. It does not show that
Pangram has it. A null result from a small model does not clear Pangram. Everything below is about a TF-IDF + logistic
regression detector on arXiv abstracts.

## Question and design
If a detector's human training text stops at year X, does it wrongly flag more human text written about four years later?
Two experiments, each with an early-cutoff model A, a control B with the same recipe and size, three independent
training samples, digit masking on (primary) and off (secondary), and a difference-in-differences effect
`[A(new) - A(old)] - [B(new) - B(old)]` on the false-positive rate (FPR) at the 1% threshold set on each model's own
calibration set. Intervals are 95%, from a paired paper bootstrap that also resamples calibration.

| | Pilot | Replication |
|---|---|---|
| A / B human training years | 2010-17 / 2014-21 | 2006-13 / 2010-17 (B' = the pilot's A) |
| Calibration, old test | 2016-17 | 2012-13 |
| New test | 2021 | 2017 |
| Extra | positive control (2000-05) | none |
| Seed | 20260101 | 20260102 |

Common to both: 8,000 human/AI pairs per model, 10,500 documents per held-out set, field x length matched to one
reference mix, papers with any version on/after 2022-11-01 excluded, English only, AI "fresh" mirrors (title only) from
seven generators, ASCII folding of typography, no hard-negative mining. Reading rules were committed before scoring
(`READING_RULES.md`, `READING_RULES_REP13.md`). Calibration has no 0.5 floor.

## Results (FPR effect at the 1% threshold, percentage points)
| Run | Masking | Rep 1 | Rep 2 | Rep 3 | Verdict |
|---|---|---|---|---|---|
| Pilot (2021) | on | +0.23 (-0.02, +0.49) | +0.23 (-0.03, +0.46) | +0.35 (+0.09, +0.61) | inconclusive |
| Pilot (2021) | off | +0.19 (-0.08, +0.48) | +0.18 (-0.05, +0.46) | +0.34 (+0.08, +0.57) | inconclusive |
| Replication (2017) | on | -0.07 (-0.24, +0.30) | +0.30 (+0.05, +0.50) | +0.23 (-0.05, +0.47) | inconclusive |
| Replication (2017) | off | +0.07 (-0.18, +0.30) | +0.26 (+0.03, +0.50) | +0.31 (+0.04, +0.52) | inconclusive |

"Cutoff effect" needed all three intervals above zero; no run met it. "No practically important effect" needed all three
inside +/-0.5 pp and a working control; no run met it (pilot: replicate 3 reaches +0.6 pp and the positive control
failed; replication: negative controls were fine but replicate 3 exceeds 0.5 pp with masking off).
All 12 point estimates but one are positive, at about +0.2 to +0.35 pp on a 1% baseline.

**Controls.**
- Positive control (pilot, trained 2000-05, one replicate): +0.25 pp (-0.02, +0.58) on, +0.29 (-0.04, +0.58) off. Interval
  includes zero and the estimate barely exceeds A's, so by our rule it did **not** work. The setup may be too weak to read
  a null. Its docs were uneven by year (895 in 2000, 1,515 per year 2003-05) because early cs is scarce.
- Negative controls (A vs A', same years, different samples): FPR effects -0.09 to +0.07 pp (pilot) and -0.22 to +0.04 pp
  (replication, masking on); all intervals cover zero.

## Exploratory results (not used for verdicts)
- **Mean log-odds effect, standardised by each model's calibration SD:** positive in all 12 comparisons, intervals above zero.
  Pilot +0.032 to +0.045 SD (positive control +0.082); replication +0.039 to +0.050 SD. Negative controls: -0.003 to +0.013
  (pilot) and +0.003 to +0.010 (replication), i.e. roughly a quarter of the effect or less. The bootstrap captures
  test-set noise only, not variation between training samples, so these intervals understate the uncertainty; the
  replicates are the better guide, and they agree.
- **0.1% threshold:** effects +0.0 to +0.11 pp, every interval covers zero (few events).
- **AI recall at the 1% threshold:** 0.988-0.997 for every model in every period; no clear A/B difference. 0.8% (pilot)
  to 1.5% (replication) of pairs lack a mirror and are dropped; these are mostly very short abstracts.
- **Harder text, not only cutoff:** in the pilot both A and B flag more 2021 text than 2016-17 text (B alone: about 0.9% to 1.3%).
  Only the extra rise in A counts as the cutoff effect.
- **Top features (pilot, masking on, `scripts/top_features.py`):** A's 2016-17 to 2021 mean score shift is 0.45-0.49 log-odds
  against B's 0.29-0.35; character n-grams carry about two thirds. The words that push 2021 text towards "AI" more in A than
  in B are machine-learning vocabulary (deep, training, tasks, neural, applications, framework) and paper phrasing
  (we propose, this work, our). Nothing Covid-related is near the top. The effect is diffuse: the top feature is about 1% of the
  gap. So most of what we see looks like topic drift inside cs (not removed by matching on four coarse fields), not style.
  Hypothesis only: A never saw such words in human text but the AI mirrors use them.

## What we can and cannot conclude
- A cutoff effect on the mean score is small but consistent across two experiments, two cutoffs, both masking settings and
  six training samples. At the 1% FPR threshold it is about 0.2-0.3 extra false positives per 100 human abstracts, and only
  sometimes distinguishable from zero.
- The replication without Covid-era text did not change the picture, so Covid vocabulary is not the explanation.
- This does not show that Pangram has an era-cutoff bias, and does not clear it either. Pangram is a neural model trained
  on much more varied text; arXiv abstracts may not generalise to blogs or essays; and this design cannot measure people
  starting to write like chatbots.

## Limitations
- Positive control failed and was uneven by year; the replication has none.
- C was selected by dev AUC (about 0.999, saturated) and sat at the grid edge (100) for nearly all models; the grid was not extended.
- Mirrors are missing for 0.8-1.5% of documents, skewed short. One retry pass was done for the pilot only.
- Two generators have mandatory reasoning; providers are pinned; the generator mix differs from upstream's Together mix but is
  identical across A and B.
- ASCII folding and the English filter were added after the reading rules were committed, before any scoring.
- The replication's B' models are the pilot's A models, so those are reused as a control; the two experiments are not pooled.
- Calibration/test thresholds are single sets per experiment; only the training sample is replicated.
- ModernBERT, dated blogs/essays and verified 2025-26 human text are untested.

## Reproduce
`scripts/reproduce.sh` (tests, both split builders, all four scoring runs, top features). Mirrors come from paid API calls
(about $13 in total for 65,000 mirrors) and are reused from `data/mirrors/fresh.jsonl`. Raw outputs: `data/results/`.
Pinned upstream commit and package versions: `ENVIRONMENT.txt`, `requirements.lock.txt`.
