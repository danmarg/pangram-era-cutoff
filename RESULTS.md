# Era-cutoff experiment: results note (arXiv abstracts; Part 1 bag-of-words, Part 2 neural)

> **How to read this note.** The neural (ModernBERT) experiment in Part 2 is the main result. The bag-of-words runs in Part 1 use a far simpler detector than Pangram (word and letter-group counts, no context) and are reported because they were planned and run first; they are not evidence about Pangram. See `README.md`.


**Read this first.** A positive result here shows that this training recipe can create the bias. It does not show that
Pangram has it. A null result from a small model does not clear Pangram. Part 1 below is about a TF-IDF + logistic regression detector on arXiv abstracts; Part 2 covers a ModernBERT detector.

## Question and design
If a detector's human training text stops at year X, does it wrongly flag more human text written about four years later?
Two experiments, each with an early-cutoff model A, a control B with the same recipe and size, three distinct training samples (disjoint training documents, shared test sets), digit masking on (primary) and off (secondary), and a difference-in-differences effect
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
reference mix, papers with any recorded version on/after 2022-11-01 excluded (`update_date` can still be later; see Limitations), English only, AI "fresh" mirrors (title only) from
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
11 of 12 point estimates are positive (range -0.07 to +0.35 pp on a 1% baseline).

**Controls.**
- Positive control (pilot, trained 2000-05, one replicate): +0.25 pp (-0.02, +0.58) on, +0.29 (-0.04, +0.58) off. Interval
  includes zero and the estimate barely exceeds A's, so by our rule it did **not** work. The setup may be too weak to read
  a null. Its docs were uneven by year (895 in 2000, 1,515 per year 2003-05) because early cs is scarce.
- Negative controls (A vs A', same years, different samples): FPR effects -0.09 to +0.07 pp (pilot) and -0.22 to +0.04 pp
  (replication, masking on); all intervals cover zero.

## Exploratory results (not used for verdicts)
- **Mean log-odds effect, standardised by each model's calibration SD:** positive in all 12 comparisons, intervals above zero.
  Pilot +0.032 to +0.045 SD (positive control +0.082); replication +0.039 to +0.050 SD. Negative controls: -0.003 to +0.013
  (pilot) and +0.003 to +0.010 (replication), i.e. up to about a third of the effect. The bootstrap captures
  test-set noise only, not variation between training samples, so these intervals understate the uncertainty; the
  replicates are the better guide, and they agree.
- **0.1% threshold:** effects -0.03 to +0.11 pp, every interval covers zero (few events).
- **AI recall at the 1% threshold:** 0.988-0.997 for every model in every period; no clear A/B difference. 0.8% (pilot)
  to 1.5% (replication) of pairs lack a mirror and are dropped; these are mostly very short abstracts.
- **Harder text, not only cutoff:** in the pilot both A and B flag more 2021 text than 2016-17 text (B alone: about 0.9% to 1.3%).
  Only the extra rise in A counts as the cutoff effect.
- **Top features (pilot, masking on, `scripts/top_features.py`):** A's 2016-17 to 2021 mean score shift is 0.45-0.49 log-odds
  against B's 0.29-0.35; character n-grams carry about two thirds. The words that push 2021 text towards "AI" more in A than
  in B are machine-learning vocabulary (deep, training, tasks, neural, applications, framework) and paper phrasing
  (we propose, this work, our). Nothing Covid-related is near the top. The effect is diffuse: the top feature is about 1% of the
  gap. So most of what we see looks largely like topic drift inside cs (not removed by matching on four coarse fields); we did not test topic against style directly.
  Hypothesis only: A never saw such words in human text but the AI mirrors use them.

## What we can and cannot conclude
- A cutoff effect on the mean score is small but consistent across two experiments, two cutoffs, both masking settings and
  six training samples. At the 1% FPR threshold it is about 0.2-0.3 extra false positives per 100 human abstracts in most runs (range -0.07 to +0.35 pp), and only
  sometimes distinguishable from zero.
- The replication without Covid-era text did not change the picture, so Covid-era vocabulary is unlikely to be the main explanation.
- This does not show that Pangram has an era-cutoff bias, and does not clear it either. Pangram is a neural model trained
  on much more varied text; arXiv abstracts may not generalise to blogs or essays; and this design cannot measure people
  starting to write like chatbots.

## Limitations
- Positive control failed and was uneven by year; the replication and neural runs have none.
- The paper pool keeps papers whose arXiv `update_date` is on or after 2022-11-01 (about 5% of the 2021 test sets); dropping them changes effects by at most about 0.05 pp and no verdict (`scripts/sensitivity_update_date.py`).
- C was selected by dev AUC (about 0.999, saturated) and sat at the grid edge (100) for nearly all models; the grid was not extended.
- Mirrors are missing for 0.8-1.5% of documents, skewed short. One retry pass was done for the pilot only.
- Two generators have mandatory reasoning; providers are pinned; the generator mix differs from upstream's Together mix but is
  identical across A and B.
- ASCII folding and the English filter were added after the reading rules were committed, before any scoring.
- The replication's B' models are the pilot's A models, so those are reused as a control; the two experiments are not pooled.
- Calibration/test thresholds are single sets per experiment; only the training sample is replicated.
- Dated blogs/essays and verified 2025-26 human text are untested (ModernBERT is tested in Part 2).

## Reproduce
`scripts/reproduce.sh` (tests, both split builders, all four scoring runs, top features). Mirrors come from paid API calls
(about $13 in total for 65,000 mirrors) and are reused from `data/mirrors/fresh.jsonl`. Raw outputs: `data/results/`.
Pinned upstream commit and package versions: `ENVIRONMENT.txt`, `requirements.lock.txt`.

---

# Part 2: year-by-year preview, neural (ModernBERT) experiment, and a scenario extrapolation

Same wording applies: a positive result shows the recipe can create the bias, not that Pangram has it; a null from a replica
does not clear Pangram.

## Year-by-year BoW preview (`READING_RULES_YEARS.md`, exploratory sizing run)
FPR effect at 1% by year (A 2010-17 vs B 2014-21, masking on, 10,000 abstracts per year): 2018 +0.12 to +0.17 pp, 2019 +0.09 to +0.16,
2020 +0.20 to +0.26, 2021 +0.24 to +0.36; slopes +0.03 to +0.09 pp/yr; verdict inconclusive (masking on) and "no practically
important trend" (off, by a hair). The standardised log-odds effect grows clearly with year (+0.015 SD in 2018 to +0.04-0.05 in 2021).

## Neural experiment (`READING_RULES_NEURAL.md`, committed before scoring)
E = ModernBERT-base fine-tuned on human text 2010-17, L = same recipe on 2014-21 (the pilot's A and B document sets and mirrors,
8,000 pairs, 2 epochs, upstream recipe, seeds recorded in `runs/*/run.json`). 12 runs (2 arms x 2 masking x 3 samples) on one
NVIDIA L4: about 11.4 min training plus about 10 min scoring per run, roughly 4.4 hours in total. Dev AUC 1.0000 in the run inspected (not archived for the others). Tests: pilot
calibration and old-test sets (2016-17) and 20,000 abstracts for each of 2018-2021 (field x length matched).

FPR effect at the 1% threshold, percentage points (95% interval):
| Masking | Rep | 2018 | 2019 | 2020 | 2021 | Slope (pp/yr) |
|---|---|---|---|---|---|---|
| on | 1 | +0.24 (+0.01, +0.43) | +0.20 (-0.01, +0.42) | +0.15 (-0.09, +0.37) | +0.13 (-0.07, +0.39) | -0.04 |
| on | 2 | +0.17 (-0.11, +0.34) | +0.03 (-0.21, +0.21) | +0.22 (-0.02, +0.45) | +0.14 (-0.10, +0.38) | +0.01 |
| on | 3 | +0.04 (-0.20, +0.25) | +0.06 (-0.13, +0.30) | +0.25 (0.00, +0.50) | +0.13 (-0.13, +0.37) | +0.05 |
| off | 1 | -0.03 (-0.20, +0.23) | +0.12 (-0.07, +0.36) | +0.08 (-0.12, +0.33) | +0.05 (-0.18, +0.30) | +0.02 |
| off | 2 | +0.26 (+0.02, +0.46) | +0.18 (-0.03, +0.41) | +0.31 (+0.06, +0.50) | +0.30 (+0.06, +0.55) | +0.02 |
| off | 3 | -0.02 (-0.23, +0.21) | +0.04 (-0.22, +0.27) | +0.14 (-0.11, +0.40) | +0.12 (-0.13, +0.37) | +0.05 |

- **Masking on (primary): "no practically important effect".** (There is no positive control for the neural runs, so this means no effect above 0.5 pp was detected.) Every 2021 interval is within +/-0.5 pp, every slope interval within
  +/-0.15 pp per year, and all three negative controls (E_i vs E_j) cover zero. No cutoff effect (2021 intervals include zero in
  all three) and no dose-response (slopes -0.04, +0.01, +0.05 pp/yr).
- **Masking off (secondary): "inconclusive".** Replicate 2's 2021 interval reaches +0.55 pp, and one negative control
  (E1 vs E3, 2021) excludes zero at -0.29 pp (-0.58, -0.05). That means differences between training samples alone can be
  about as large as the effects measured, which the bootstrap (test-set noise only) does not capture.
- **0.1% threshold (exploratory):** 2021 effects -0.015 to +0.05 pp, all intervals cover zero.
- **Mean log-odds (exploratory):** 2021 effect +0.013 to +0.039 SD (on) and +0.020 to +0.049 SD (off), positive in all six runs,
  with a clearly positive slope in only some (masking on: replicate 3 only; off: all three).
  Caveat: the neural negative controls (two early models, different training samples) differ by up to -0.037 SD in 2021 (masking off: -0.036 (-0.052,-0.021) and -0.037 (-0.053,-0.021); masking on: -0.017 (-0.032,-0.002)), the same size as the early-vs-control effects, so training-sample differences alone can move the mean score as much as the cutoff effect. Several early-vs-control intervals include or touch zero (masking on: +0.013 (-0.002,+0.028), +0.016 (0.000,+0.031)).
- **Compared with BoW:** the neural effect is smaller and less consistent (2021: about +0.05 to +0.30 pp against +0.2 to +0.35 pp)
  and does not grow reliably with year.
- **Limits.** ModernBERT's own pretraining includes post-2017 text, shared by E and L but plausibly shrinking drift. One domain,
  8,000 pairs, 1% operating point, one cutoff.

## Scenario extrapolation to Pangram (`SCENARIO_METHOD.md`; EXPLORATORY and ILLUSTRATIVE; `scripts/scenario.py`)
Method fixed before the neural E-vs-L results were examined. Assumptions the user asked for: (a) yearly language drift is
roughly constant across 2013-2022 and 2022-2026; (b) Pangram corrects for drift, so a replica overstates its bias.
These are not verified, and neither is a given. The result is a what-if, not a measured bound.

- **Relative effect** rho = [E(2021)/E(old)] / [L(2021)/L(old)] FPR at the 1% threshold, 4 years after E's cutoff:
  1.14 to 1.20 (masking on) and 1.04 to 1.35 (off); the intervals include 1.0 in five of six runs (replicate 2 with masking off:
  1.35, 1.06 to 1.69).
- **Applied to Pangram 4's baseline** (0.0041% = 41 of 1,000,000 English FineWeb human documents, 95% CI 0.0032-0.0050%, at its
  production threshold; [model card](https://www.pangram.com/research/model-card/pangram-4)), scaled log-linearly by gap g years as
  rho^(g/4):
  | Gap | Scenario FPR (point, range over six runs) | Range of 95% intervals |
  |---|---|---|
  | 1 year | 0.0041 to 0.0044% | 0.0039 to 0.0047% |
  | 2 years | 0.0042 to 0.0048% | 0.0038 to 0.0053% |
  | 4 years | 0.0043 to 0.0055% | 0.0035 to 0.0069% |
  | 8 years | 0.0044 to 0.0075% | 0.0029 to 0.0117% |
  So under these assumptions the cutoff effect would add up to about 1.35x to Pangram's reported rate at four years (and about
  1.8x at eight, from rho squared), with no effect distinguishable from zero in most runs. The additive pp effect measured at the
  1% threshold cannot be carried to a 0.004% operating point and is not used.
- **Why this is not an upper bound.** (b) is untested and the direction of the architecture and data gap is unknown; arXiv drift
  is partly machine-learning topic drift that may differ elsewhere; Pangram may refresh its human data; the calculation uses a
  1% operating point (about 100 events per set) and extrapolates to about 1 in 24,000; Pangram's baseline is on FineWeb, ours on
  arXiv; and nothing here measures post-2022 human writing that has itself become more chatbot-like. If (b) holds and the replica is
  in fact worse than Pangram, the figures above would be the high end of this what-if, still not a proven bound.
