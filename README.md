# Does an AI-text detector trained on old human writing over-flag newer human writing?

An "era-cutoff" experiment. Everything here was run on arXiv abstracts with small stand-in detectors, **not on Pangram**.

> **Read this first.** A positive result here would show only that this training recipe *can* create the bias. It would not show
> that Pangram has it. A null result from a small model does not clear Pangram. Nothing in this repository measures Pangram.

## TL;DR (plain language)

**The worry.** AI-text detectors learn what "human writing" looks like from text written before some date (for Pangram, before
about 2022, so that the human examples can't be AI-written). Language keeps changing. Critics say a detector frozen in time may
start to flag *newer* human writing as AI just because it looks unfamiliar.

**What we did.** We can't wait for 2030, so we used the past. We trained pairs of detectors that differ only in which years of
human text they saw: one that stopped at 2017, and a control that saw text up to 2021. Then we asked how often each wrongly
flags human-written abstracts from the years after the early one's cutoff. Same data recipe, same size, field and length mix
matched, three independent training samples, and every test written before ChatGPT. Our main stand-in is a **neural network
(ModernBERT)**, the same kind of model as modern detectors, though much smaller and trained on far less data than Pangram's.
We also ran an **extremely simple word-counting detector** (bag-of-words). It is wildly simpler than Pangram: it only counts which
words and letter groups appear, so it can't use context, and its mistakes are of a different kind. We include it only because
we planned and reported it first, and it gives a rough sense of the effect size. **Don't read it as a weaker Pangram.**

**What we found.**
- **Neural detector (the main result):** the early-cutoff model flagged about **1 extra human abstract per 1,000** four years
  after its cutoff, with statistical noise about as large as the effect. Under our pre-written rules, the main setting counts
  as "no practically important effect" and the secondary setting as "inconclusive". The effect did not clearly grow with the years.
- **Word-counting detector (secondary, much simpler):** a bit larger, about **2 to 3.5 extra false alarms per 1,000** human
  abstracts at a setting where about 10 per 1,000 are flagged anyway, and only sometimes clearly distinguishable from zero. Its
  average "looks like AI" score drifted upward clearly with years since the cutoff. The neural model, in the same setup, showed a
  smaller effect, so the simple model's numbers should not be taken as a guide to what a neural detector does.
- Much of the drift we could see is *topic* change (the rise of machine-learning vocabulary), not a change in writing style.

**What we can't say.** Whether Pangram itself has this problem. Pangram is a far bigger model trained on far more varied text
with its own corrections. As a purely illustrative what-if, we scaled our neural result onto Pangram 4's published error rate
(0.0041% on web text): under two explicit assumptions it would rise to about 0.004-0.0075% (1x to 1.8x). That is a scenario,
not an estimate, and is not a proven upper bound. It also can't capture people starting to write like chatbots after 2022,
which this design cannot measure.

## Results at a glance
**Main result: the neural row.** The bag-of-words rows come from a much simpler kind of detector and are shown for completeness (see the caveat below the table).

FPR effect = extra false-positive rate on newer human text for the early-cutoff model, relative to the control model's change
over the same period, measured at the point where each model flags 1% of old human text. Percentage points; 95% intervals in
parentheses; three independent training samples each. Full tables: [RESULTS.md](RESULTS.md).

| Experiment | Early-cutoff model | Control | Test | Result (masking on) | Verdict |
|---|---|---|---|---|---|
| **Neural (ModernBERT), main** | 2010-17 | 2014-21 | 2018..2021 | 2021: +0.13 (-0.07, +0.39), +0.14 (-0.10, +0.38), +0.13 (-0.13, +0.37) | no practically important effect |
| Pilot, bag-of-words (simple) | 2010-17 | 2014-21 | 2021 vs 2016-17 | +0.23 (-0.02, +0.49), +0.23 (-0.03, +0.46), +0.35 (+0.09, +0.61) | inconclusive |
| Replication, bag-of-words (simple) | 2006-13 | 2010-17 | 2017 vs 2012-13 | -0.07 (-0.24, +0.30), +0.30 (+0.05, +0.50), +0.23 (-0.05, +0.47) | inconclusive |
| Year-by-year, bag-of-words (simple) | 2010-17 | 2014-21 | 2018..2021 | 2021: +0.24 to +0.36; slopes +0.03 to +0.09 pp/yr | inconclusive |

**Caveat on the bag-of-words rows.** That detector turns each abstract into counts of words and short letter sequences and fits a linear
model. It has no sense of word order or context and is far simpler than Pangram (a large language-model-based classifier with
many training stages), so how it reacts to vocabulary drift tells us little about how Pangram would. Its effects are not
evidence about Pangram, and we did not use them in the Pangram scenario below.

Masking off (the secondary setting) gave the same verdicts, except that the year-by-year bag-of-words run reads "no practically important trend" (by a hair) and the neural experiment reads "inconclusive": one
2021 interval reaches +0.55 pp and one negative control (two models from the same recipe) differs by -0.29 pp, so differences
between training samples alone can be about as big as the effects. The positive control in the pilot (trained 2000-05) did not
work (+0.25 pp, interval including zero), which means the pilot setup may be too weak to read a null.

What the "verdicts" mean (written and committed before scoring, see "Pre-registration" below): a *cutoff effect* needs the 95%
interval above zero in all three samples; *no practically important effect* needs every interval within +/-0.5 pp plus working
controls; anything else is *inconclusive*.

## Design in brief
- **Data.** arXiv abstracts 2000-2021 ([open-index/open-arxiv](https://huggingface.co/datasets/open-index/open-arxiv)). Papers with
  any version created on or after 2022-11-01 are excluded; English only; 50-1,500 words.
- **AI text.** One AI "mirror" per human abstract, written from the title only (upstream's "fresh" mode) by seven generator models
  via OpenRouter, assigned round-robin, identical across arms. 65,030 mirrors, about 99% coverage of the documents that needed one.
- **Matching.** Every training and test set uses the same field mix (physics, math, cs, other) and length bins, drawn per year,
  so field and length can't pose as language drift. Held-out sets are disjoint from all training data and from each other.
- **Detectors.** Bag-of-words: upstream Wizard Boxer's TF-IDF + logistic regression (word 1-2-grams and character 3-5-grams),
  regularization chosen on a dev set. Neural: upstream's ModernBERT-base fine-tune (2 epochs, lr 3e-5). 8,000 human/AI pairs
  per model. Thresholds are set on each model's own calibration set with no floor.
- **Statistics.** Difference in differences, `[A(new)-A(old)] - [B(new)-B(old)]`, paired paper bootstrap (2,000 draws,
  calibration resampled). Digit masking on is primary (it hides years) and off is secondary.
- **Controls.** Positive: a model trained on 2000-05 (pilot only). Negative: two models from the same years but different samples.
- Wizard Boxer's code and data are the upstream recipe ([benjamin-recht/wizard-boxer](https://github.com/benjamin-recht/wizard-boxer),
  commit `5558cb86128446937cf6598e227ea4d23d478eb6`).

## Code review and sensitivity checks
A code review (high effort) ran over `era_cutoff/`, `scripts/` and `tests/` before publishing. Findings and what they mean for the results:

| Finding | Effect on results | Action |
|---|---|---|
| **Pool ignored arXiv `update_date`** (papers whose metadata was updated on or after 2022-11-01 stayed in): 5.2% of the 2021 pilot test set and 2.0% of its control's training set vs under 1% of the old sets. Their abstracts could in principle have been edited after ChatGPT. | Checked, **does not change any verdict**. Dropping those papers from the test sets (all four experiments, from saved scores) moves effects by at most about 0.05 pp and leaves every verdict unchanged. Re-running the pilot (masking on) with them removed from *everything*, training included: +0.26 (0.00, +0.49), +0.23 (-0.05, +0.40), +0.34 (+0.08, +0.59), still inconclusive. Not re-checked: training-side cleaning for the replication and neural runs. | Documented, pool code left as run so results match the code; `scripts/sensitivity_update_date.py`, `run_pilot.py --exclude-updated`. |
| C grid tops out at 100, dev AUC saturated (about 0.999), so C is chosen at the edge. B3 got C=30 vs A3's 100 in the pilot. | Does not invalidate: in the clean re-run all models picked C=100 and replicate 3's effect was unchanged (+0.34 pp). | Limitation recorded. The grid was not extended. |
| Pairs are dropped when a mirror is missing, so arms differ by about 0.3% in size. | Immaterial (a few dozen pairs); listed in the logs. | Limitation recorded. |
| Mirror generator's "resume" would skip documents that failed on transient API errors. | None: all 780 rejected entries are quality rejections. | Fixed. |
| Docstring, argument-parsing, `pipefail`, missing `torch` extra, missing FPR-branch test for `did_by_year` | None. | Fixed (29 tests pass). |
| `withdrawn` regex also drops genuine abstracts containing "withdrawn"; rate varies by year (0.25% in 2000, 0.01% in 2021). | Tiny, not AI-related. | Documented, not changed. |

Conclusion of the review: **no finding invalidates the results.** The checks are limited to the ones listed.

## Limitations
- Stand-in detectors on arXiv abstracts; Pangram's data, size, architecture (a large causal mixture-of-experts model with adapters)
  and hard-negative mining differ. Neither a positive nor a null result transfers directly.
- ModernBERT's own pretraining text extends past 2017, shared by both arms but plausibly shrinking drift.
- The measured drift is partly topic drift within computer science, not removed by matching on four coarse fields.
- Effects are small and measured at a 1% operating point (about 100 events per test set). The 0.1% threshold results are all
  indistinguishable from zero. Bootstrap intervals capture test-set noise only, not variation between training samples.
- Positive control failed and was uneven by year; no positive control in the replication or neural runs.
- Mirrors are missing for 0.8-1.5% of documents (skewed short); two generators have mandatory reasoning; generator mix differs from upstream's.
- ASCII folding and the English filter were added after the first rules were committed and before any test set was scored.
- The scenario numbers rest on two unverified assumptions and extrapolate from a 1% to about a 0.004% operating point.
- Cannot measure human writing that has itself become more chatbot-like after 2022.

## Pre-registration (chronology)
Rules and design were committed before the corresponding scoring: [READING_RULES.md](READING_RULES.md) (`9648f9f`), pipeline freeze (`ff67099`),
[READING_RULES_REP13.md](READING_RULES_REP13.md) (`58ec1c3`), [READING_RULES_YEARS.md](READING_RULES_YEARS.md) (`e3061c0`),
[READING_RULES_NEURAL.md](READING_RULES_NEURAL.md) (`66884fa`), [SCENARIO_METHOD.md](SCENARIO_METHOD.md) (`c143942`). Later analyses
(log-odds, 0.1%, top features, sensitivity checks) are labelled exploratory. [GPU_PLAN.md](GPU_PLAN.md) records the plan for the neural phase.
(Hashes refer to the original local history, which is preserved in this repository.)

---

# Reproduction notes

## What is in the repository
| Path | Contents |
|---|---|
| `era_cutoff/` | pool builder, split builder, detector, analysis (calibration, DiD bootstrap), neural trainer |
| `scripts/` | one script per step (see below); `reproduce.sh` runs the CPU part |
| `tests/` | 29 tests: splits (no overlap, year ranges, matching), analysis (known effects recovered, nulls), normalization, neural resume |
| `archive/splits/` | exact paper assignments for every set (pilot, replication, year sets) and manifests |
| `archive/mirrors/fresh.jsonl.gz` | all 65,030 generated AI mirrors; `rejected.jsonl` has the 780 rejections |
| `archive/results/` | JSON results and raw scores for every bag-of-words run, sensitivity and scenario outputs |
| `archive/neural_runs/` | raw scores and `run.json` (seeds, config) for all 12 neural runs |
| `READING_RULES*.md`, `SCENARIO_METHOD.md`, `GPU_PLAN.md` | pre-committed rules and plans; `RESULTS.md` has full tables; `CLAUDE.md` is the original brief |
Not included: raw arXiv data and upstream's data (download), model weights (not saved for BoW; neural checkpoints were not kept).

## Environment
- Python 3.12+ (we used 3.14.10 on NixOS; the GPU VM used 3.10 with `uv`). Pinned packages: `requirements.lock.txt` (`uv.lock` for the CPU part;
  `uv sync --extra gpu` adds torch and transformers). On NixOS, `source env.sh` provides libstdc++ for compiled wheels; elsewhere it is a no-op apart from `PYTHONHASHSEED=0`.
- Clone upstream at the pinned commit (not tracked here): `git clone https://github.com/benjamin-recht/wizard-boxer upstream && git -C upstream checkout 5558cb86128446937cf6598e227ea4d23d478eb6`. `era_cutoff/detector.py` imports `upstream/data_utils.py` (text normalization) and `scripts/generate_mirrors_or.py` imports upstream's mirror prompt.
- Hardware used: CPU part on 4 cores / 7 GB RAM (peak about 1.9 GB per process, two ran at once); neural part on one NVIDIA L4 (24 GB) in a Google Cloud `g2-standard-4` VM (16 GB RAM, 50 GB disk; peak 10 GB GPU memory, 3 GB host RAM).

## Quick path: re-run the analyses from archived outputs (minutes, no downloads)
```
uv sync && source env.sh
bash scripts/restore_archive.sh      # copies splits + mirrors into data/
```
Archived raw scores let you recompute every effect without retraining: `did_effect` / `did_by_year` in `era_cutoff/analysis.py`,
`scripts/scenario.py` and `scripts/sensitivity_update_date.py` read score files (the neural ones from `runs/<name>/scores.parquet`: copy `archive/neural_runs/*` to `runs/`).

## Full path (CPU part)
1. `python scripts/download_data.py` (open-arxiv 2000-2021, about 0.9 GB).
2. `bash scripts/restore_archive.sh` to use the archived mirrors (recommended). To regenerate instead: put `OPENROUTER_KEY=...` in `.env` (never commit it) and run `python scripts/generate_mirrors_or.py --all --budget 12 --workers 64` once per splits file (`--splits data/splits_rep13/assignments.parquet` for the replication). Cost was about $13 for 65,000 mirrors; models and provider pins are listed at the top of that script and may change over time, so regenerated mirrors will differ.
3. `bash scripts/reproduce.sh` (about 1-1.5 h): tests, eligible-paper index, all four split builders (fixed seeds 20260101-04), pilot, replication and year-by-year runs for both masking settings, top features.
Outputs go to `data/results/`; compare with `archive/results/`. Bag-of-words training is deterministic, so the three replicates differ by training sample (which documents), not by seed.

## Neural runs (GPU, about $4-5 and 4.4 hours)
1. Locally: `python scripts/export_gpu_bundle.py` builds `data/gpu_bundle` (about 126 MB: abstracts for the needed ids, mirrors for training pairs, assignments).
2. On the GPU machine: copy the repo (`git archive`), `upstream/data_utils.py` and the bundle contents into `data/`; `uv venv --python 3.10 .venv`; install torch (CUDA wheel matching the driver, we used cu128), `transformers`, `scikit-learn`, `pandas`, `pyarrow`, `numpy`.
3. `nohup bash scripts/neural_queue.sh &` runs the 12 runs (E = early cutoff 2010-17, L = control 2014-21, 3 samples, masking on/off). Seeds are `100*rep` (E) and `100*rep+1` (L), recorded in each `run.json`. Runs checkpoint every 200 steps and resume exactly (data order and dropout depend only on seed and step; `tests/test_neural.py` checks this). One run: about 11 min training, 10 min scoring.
4. `bash scripts/sync_runs.sh` (edit the SSH host alias) pulls `runs/*/scores.parquet` back; then `python scripts/analyze_neural.py --mask on|off`, `python scripts/scenario.py`, `python scripts/sensitivity_update_date.py`. GPU nondeterminism means a re-run's logits may differ slightly from the archived ones; we did not test bitwise reproducibility.

## Script map
`rebuild_pool.py` (eligible index) - `build_splits*.py` (matched splits; the `_rep13` and `_years` builders exclude papers used earlier) - `generate_mirrors_or.py` (OpenRouter mirrors, resumable, budget-capped) - `run_pilot.py`, `run_rep13.py`, `run_years.py` (BoW models, scores, effects, verdicts) - `top_features.py` (feature attribution) - `train_neural.py`, `neural_queue.sh`, `analyze_neural.py` (neural) - `scenario.py`, `sensitivity_update_date.py` (exploratory) - `verify_arxiv.py`, `verify_mirrors.py`, `explore_pool.py`, `smoke_test.py`, `measure_memory.py` (checks done along the way).

## Seeds and fixed choices
Split seeds 20260101 (pilot), 20260102 (replication), 20260103 (BoW year sets), 20260104 (neural year sets). Bootstrap seed 0, 2,000 draws (1,000 in the sensitivity script). Logistic regression `random_state=1337` (irrelevant: deterministic solver). Mirror generation: temperature 0.7, round-robin over seven generators, provider pins in the script.
