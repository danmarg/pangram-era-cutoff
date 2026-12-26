# Does an AI-text detector trained on old human writing over-flag newer human writing?

An "era-cutoff" experiment on arXiv abstracts, using small stand-in detectors. **It does not test Pangram or any commercial detector.**

> **Bottom line.** With a neural-network detector, the one trained only on older human writing had a false-alarm rate on *newer* human
> writing that was about **1 per 1,000 abstracts** higher than a control's four years after its cutoff, as a point estimate in our main setting (point estimates +0.13 to
> +0.14 pp against a baseline false-alarm rate of 1%; a relative effect of about 1.04 to 1.35 across the six neural runs). The uncertainty ranges include zero in all three main-setting samples
> (and in two of three in the secondary setting), so we cannot tell this from no effect, and they extend up to about 4-5.5 per 1,000.
> A simpler word-counting detector showed somewhat larger effects. None of this shows whether Pangram has the problem, and a small
> test like this cannot clear it either.

**Contents:** [Plain-language summary](#plain-language-summary) · [Results at a glance](#results-at-a-glance) ·
[Technical summary](#technical-summary) · [Pangram scenario](#illustrative-scenario-what-if-this-effect-applied-to-pangram) ·
[Limitations](#limitations) · [Pre-registration](#pre-registration-chronology) ·
[Reproduction notes](#reproduction-notes)

---

## Plain-language summary

**Why anyone cares.** AI-text detectors are used to judge whether a person wrote something themselves, for example a student essay
or a job application. A detector learns what "human writing" looks like from examples. To be sure those examples really are human,
detector makers use text written *before* AI chatbots became common (typically before about 2022). But language keeps changing.
The worry is that a detector frozen in time may come to treat newer human writing as unfamiliar, and unfamiliar looks like "AI". If so,
real people would be wrongly accused.

**What we tested.** We can't wait for 2030 to find out, so we used the past as a stand-in for the future. We built pairs of detectors
that are identical except for *which years of human writing they learned from*: an "early" one that learned only from text up to 2017,
and a "control" that also saw text up to 2021. Then we showed both detectors human-written abstracts from later years (all first submitted before ChatGPT, so almost certainly human; see Limitations for the one caveat) and counted how often each wrongly said "AI". If the early detector's false alarms rise
more than the control's, the gap suggests the cutoff itself is causing trouble. We repeated everything with three training samples (different training documents, the same test sets), matched subject and length across all sets, and wrote down how we'd judge the results *before* looking at them.

We used two kinds of detector:
- A **neural network** (the main result), the same general kind of model modern detectors use, though far smaller and trained on far less data.
- An **extremely simple word-counting detector** (secondary). It only counts which words and letter groups appear, with no sense of context,
  and is wildly simpler than Pangram. Please don't read it as a weaker Pangram. We report it because we planned and ran it first.

**What we found.**
- **Neural detector:** four years after its cutoff, the early detector flagged about **1 extra human abstract per 1,000**. The uncertainty was about as big as that, so we can't tell it from zero (the upper ends of the ranges are 4-5.5 per 1,000). By our pre-written rules: "no practically important effect" in
  the main setting, "inconclusive" in the secondary one. The gap did not reliably grow as the years got further from the cutoff.
- **Word-counting detector:** somewhat larger effects: often **2 to 3.5 extra per 1,000** (11 of 12 runs positive; one slightly negative), only sometimes clearly distinguishable from zero. The early-minus-control difference in its average "looks like AI" score grew steadily with distance from the cutoff (the negative controls reach about a third of that effect).
- **Much of the drift looks like topic change.** In the word-counting detector, the words pushing newer text toward "AI" were largely machine-learning vocabulary ("deep", "training", "neural"), which fits computer-science papers changing a lot over these years. We did not test topic against style directly.

**What this does not tell us.** Whether Pangram has the problem. Pangram is built on a language-model backbone and trained on much more varied text than ours, and it may include corrections for this kind of drift that we can't see. We also can't measure people who have started to write like chatbots since
2022. Section [Pangram scenario](#illustrative-scenario-what-if-this-effect-applied-to-pangram) shows a what-if calculation; it is
illustrative, not an estimate.

---

## Results at a glance

**The metric.** Each detector is set so that it wrongly flags 1% of the *older* human abstracts (a "1% false-positive rate"). We then
measure how much its false-alarm rate rises on *newer* human abstracts, and subtract the rise seen in the control detector (that
removes the part of the rise that is just "newer text is harder"). Numbers below are that leftover, in percentage points (pp);
+0.1 pp means 1 extra false alarm per 1,000 human abstracts. Brackets are 95% intervals that reflect test-set sampling noise only; the three samples used different training documents but the same test sets, so they are not three fully independent confirmations.

| Experiment | Early model trained on | Control trained on | Tested on | Result, 3 samples (masking on) | Verdict |
|---|---|---|---|---|---|
| **Neural (ModernBERT), main** | 2010-17 | 2014-21 | 2018 to 2021 (2021 shown), vs 2016-17 | +0.13 (-0.07, +0.39), +0.14 (-0.10, +0.38), +0.13 (-0.13, +0.37) | no practically important effect |
| Pilot, word-counting | 2010-17 | 2014-21 | 2021, vs 2016-17 | +0.23 (-0.02, +0.49), +0.23 (-0.03, +0.46), +0.35 (+0.09, +0.61) | inconclusive |
| Replication, word-counting | 2006-13 | 2010-17 | 2017, vs 2012-13 | -0.07 (-0.24, +0.30), +0.30 (+0.05, +0.50), +0.23 (-0.05, +0.47) | inconclusive |
| Year-by-year, word-counting | 2010-17 | 2014-21 | 2018 to 2021 | 2021: +0.24 to +0.36; trend +0.03 to +0.09 pp per year | inconclusive |

**What the verdicts mean** (rules fixed and committed before scoring): *cutoff effect* = the 95% interval is above zero in all three
samples; *no practically important effect* = every interval lies within +/-0.5 pp and the controls behave; *inconclusive* = anything else.
The neural experiment also needs the trend across years to be within +/-0.15 pp per year. The neural experiment has no positive control, so "no practically important effect" there means *no effect larger than 0.5 pp was detected*, not that there is none.

**Caveat on the word-counting rows.** That detector turns each abstract into counts of words and short letter sequences and fits a
linear model. It cannot use word order or context and is far simpler than Pangram (a language-model-based classifier trained in two stages, per its model card), so how it reacts to vocabulary drift says little about Pangram. Its effects are not evidence about Pangram and were not
used in the Pangram scenario.

**Secondary setting.** Re-running with "digit masking" off (digits and years left visible; the main runs hide them so the model can't
just read years) gave the same verdicts, except that the year-by-year word-counting run reads "no practically important trend" (by a
hair) and the neural experiment reads **inconclusive**: one 2021 interval reaches +0.55 pp, and one negative control (two models
from the *same* recipe) differs by -0.29 pp. That tells us differences between training samples alone can be about as big as the
effects we measure. The exploratory average-score (log-odds) effect shows the same pattern: the neural early-vs-control effect is +0.013 to +0.049 SD, but the negative controls reach -0.037 SD. The pilot's positive control (a detector trained only on 2000-05 text, expected to show a larger effect) did not
show one (+0.25 pp, interval including zero), so the pilot setup may be too weak to read a null result. On the exploratory average-score measure it did show about twice the effect (+0.08 SD against +0.03 to +0.05 SD for the early models).

Full tables, secondary measures and per-year numbers: [RESULTS.md](RESULTS.md).

---

## Technical summary

### Naming
Bag-of-words (BoW) arms are **A** (early cutoff) and **B** (control); neural arms are **E** (early) and **L** (late/control). "Replicate"
means one of three distinct training samples (disjoint training documents, shared test sets), r = 1..3. "Old" test = the early model's last years; "new" = later years.

### Data and splits
- **Source.** arXiv abstracts 2000-2021 ([open-index/open-arxiv](https://huggingface.co/datasets/open-index/open-arxiv)). Eligibility: 50-1,500
  words; English (share of common English function words at least 0.15); not withdrawn; no duplicate text hash or id; **no recorded arXiv version created on or after 2022-11-01** (the `update_date` metadata can still be later; see Limitations). Year = year of the shard (equals first-version year for 99.6-100% of papers). Eligible pool: 1,729,028 papers.
- **Matching.** Every set is drawn per year with the same reference mix over 4 fields (physics, math, cs, other) x 4 length bins (word-count edges 104/143/190),
  where the reference mix is the equal-year-weighted 2010-2021 average, using largest-remainder allocation and seeded shuffles. Field and length can't pose as drift
  (raw data drift a lot: cs 1.5% in 2000 to 35% in 2021, median length 107 to 159 words).
- **Sets (pilot).** Per model and replicate: 8,000 training pairs (1,000 per year) and 800 dev pairs (100 per year). Shared calibration, old-test and
  new-test sets: 10,500 human abstracts each, disjoint from all training sets, from each other and across replicates. Replication: same sizes with
  calibration/old 2012-13 and new 2017; B' is exactly the pilot's A (same documents), A' adds 2006-09 documents. Neural year tests: 20,000 abstracts per year 2018-2021.
  `scripts/build_splits*.py` check year ranges, disjointness, text-hash duplicates and matched distributions (`era_cutoff/splits.py::validate`).
- **AI text ("mirrors").** One AI abstract per human abstract, written from the title, field and target length only ("fresh" mode of the upstream recipe),
  by seven generator models via OpenRouter assigned round-robin (identical across arms), temperature 0.7, providers pinned (see the roster in
  `scripts/generate_mirrors_or.py`). 65,030 mirrors; 780 rejected (too short, truncated or non-English); about 99% coverage of documents that needed one. Pairs without a mirror are dropped, so arms differ by about 0.3% in size.
- **Preprocessing (both classes).** Upstream's `normalize_text` (NFKC, quotes, optional digit masking) followed by an ASCII fold of typographic characters
  (`era_cutoff/detector.py`), because some generators emit characters human abstracts don't.

### Detectors
- **BoW (A/B/P).** `TfidfVectorizer` word 1-2-grams (min_df 3) plus `char_wb` 3-5-grams (min_df 5), sublinear tf, no feature caps (about 192k features), logistic regression (lbfgs,
  tol 1e-6) with C chosen from {0.3, 1, 3, 10, 30, 100} by dev AUC (which is saturated at about 0.999, so C sits at the top of the grid, 100, for nearly all models; the grid was not extended). Same recipe as upstream, minus its threshold floor. Deterministic: replicates differ by training sample, not seed.
- **Neural (E/L).** `answerdotai/ModernBERT-base`, mean pooling, dropout 0.1, linear head, BCE loss, AdamW (lr 3e-5, weight decay 0.01), cosine schedule, batch 16, 2 epochs, max length 512, gradient clip 1.0,
  fp16 autocast, all layers trained. Seeds `100*rep` (E) and `100*rep+1` (L). Dev AUC was 1.0000 in the run we inspected (not archived for the others). Checkpoints every 200 steps resume exactly (`tests/test_neural.py`).
- **Scores** are raw log-odds (decision function / logits), no squashing.

### Measures and statistics
- **Threshold.** Each model's threshold is the order statistic of its raw scores on the human calibration set that gives the target false-positive rate (1% primary, 0.1% exploratory), with **no floor**
  (upstream never returns below 0.5, which can silently break matched rates).
- **Effect.** Difference in differences, `[A(new) - A(old)] - [B(new) - B(old)]`, on FPR at the model's own threshold. Exploratory: mean log-odds divided by the model's calibration SD.
- **Intervals.** Paired paper bootstrap (2,000 draws), resampling calibration, old and new sets; A's and B's scores for the same paper stay paired. These capture test-set noise, not variation between training samples.
- **Controls.** Positive: model trained on 2000-05 (pilot only, uneven by year because early cs is scarce). Negative: two models of the same arm trained on different samples (replication and neural: A'_i vs A'_j, E_i vs E_j).
- **Trend (year-by-year and neural).** OLS slope of the per-year effect against year, same bootstrap.

---

## Illustrative scenario: what if this effect applied to Pangram?

*Exploratory and illustrative; method fixed before the neural results were examined (`SCENARIO_METHOD.md`, `scripts/scenario.py`).*

1. Take the neural experiment's relative effect at 2021 (four years after the early model's cutoff): ρ = [FPR_E(2021)/FPR_E(old)] / [FPR_L(2021)/FPR_L(old)] at the 1% threshold. Across the six neural runs ρ = 1.04 to 1.35, and the
   95% interval includes 1.0 in five of six.
2. Assume (a) yearly drift is roughly constant, so the effect scales as ρ^(g/4) for a gap of g years; and (b) Pangram corrects for drift, so a replica without corrections should overstate its bias.
3. Multiply Pangram 4's published baseline false-positive rate, 0.0041% (about 1 in 24,000; 41 of 1,000,000 English FineWeb human documents, per its
   [model card](https://www.pangram.com/research/model-card/pangram-4), which gives no year breakdown for that set and no numeric threshold), by ρ^(g/4).

| Gap after cutoff | Point estimates over the six neural runs | 95% intervals (lowest to highest end) |
|---|---|---|
| 1 year | 0.0041 to 0.0044% | 0.0039 to 0.0047% |
| 2 years | 0.0042 to 0.0048% | 0.0038 to 0.0053% |
| 4 years | 0.0043 to 0.0055% | 0.0035 to 0.0069% |
| 8 years | 0.0044 to 0.0075% | 0.0029 to 0.0117% |

These are illustrative multipliers applied to Pangram's published rate, not predictions. The intervals dip below the published 0.0041% baseline, and the 8-year row extrapolates a ρ measured at 4 years.

This is **not an upper bound** and not an estimate of Pangram's bias. Assumption (b) is untested; the replica differs from Pangram in data, size and architecture (the model card describes a causal sparse mixture-of-experts backbone of unstated size; we use a 149M-parameter encoder); arXiv drift is partly machine-learning topic drift that may differ elsewhere;
Pangram may refresh its data; the calculation extrapolates from a 1% operating point to about 1 in 24,000; baselines are on different text (FineWeb vs arXiv), and the English FineWeb set has no stated dates, so it may already contain some drift (we treat it as gap 0); and nothing here measures human writing that has itself become more chatbot-like since 2022.

---

## Limitations
- Stand-in detectors on arXiv abstracts. Pangram 4's model card describes a causal sparse mixture-of-experts backbone (size not stated); ours are a 149M-parameter encoder and a linear model, and Pangram's training data, cutoff and mining practices are not stated on the model card, so we do not model them. Neither a positive nor a null result transfers directly.
- ModernBERT's own pretraining text extends past 2017, shared by both arms but plausibly shrinking drift.
- The measured drift is partly topic drift within computer science, not removed by matching on four coarse fields.
- Effects are small and measured at a 1% operating point (about 100 events per test set). The 0.1% threshold results are all
  indistinguishable from zero. Bootstrap intervals capture test-set noise only, not variation between training samples.
- Positive control failed and was uneven by year; no positive control in the replication or neural runs.
- Mirrors are missing for 0.8-1.5% of documents (skewed short); two generators have mandatory reasoning; generator mix differs from upstream's.
- ASCII folding and the English filter were added after the first rules were committed and before any test set was scored.
- The scenario numbers rest on two unverified assumptions and extrapolate from a 1% to about a 0.004% operating point.
- Cannot measure human writing that has itself become more chatbot-like after 2022.
- One domain (arXiv abstracts), one detector family per experiment, one cutoff for the neural runs.
- The paper pool keeps papers whose arXiv metadata (`update_date`) changed after 2022-11-01 (about 5% of the 2021 test set), so a few 2021 "human" abstracts might have been edited after ChatGPT. Dropping them from the test sets changes effects by at most about 0.05 pp and no verdict (one pilot interval moves from just below zero to just above) (`scripts/sensitivity_update_date.py`).

## Pre-registration (chronology)
This is self-made registration: git commits with author-set timestamps, not an external registry. Rules and design were committed before the corresponding scoring (checked against run and queue timestamps): [READING_RULES.md](READING_RULES.md) (`9648f9f`), pipeline freeze (`ff67099`),
[READING_RULES_REP13.md](READING_RULES_REP13.md) (`58ec1c3`), [READING_RULES_YEARS.md](READING_RULES_YEARS.md) (`e3061c0`),
[READING_RULES_NEURAL.md](READING_RULES_NEURAL.md) (`66884fa`), [SCENARIO_METHOD.md](SCENARIO_METHOD.md) (`c143942`; committed after the first neural pair had finished scoring and before the remaining ten runs, and before any early-vs-control comparison was computed, though git alone cannot show the latter). Later analyses
(log-odds, 0.1%, top features, sensitivity checks) are labelled exploratory. [GPU_PLAN.md](GPU_PLAN.md) records the plan for the neural phase.
(Hashes refer to the original local history, which is preserved in this repository.)

---

# Reproduction notes

## What is in the repository
| Path | Contents |
|---|---|
| `era_cutoff/` | pool builder, split builder, detector, analysis (calibration, difference-in-differences bootstrap), neural trainer |
| `scripts/` | one script per step (see "Script map"); `reproduce.sh` runs the CPU part |
| `tests/` | 29 tests: splits (no overlap, year ranges, matching), analysis (known effects recovered, nulls), normalization, neural resume |
| `archive/splits/` | exact paper assignments for every set (pilot, replication, both year-set builds); manifests for the pilot and replication (IDs only, no abstract text) |
| `archive/mirrors/fresh.jsonl.gz` | all 65,030 generated AI mirrors; `rejected.jsonl` has the 780 rejections |
| `archive/results/` | JSON results and raw scores for every bag-of-words run, plus sensitivity and scenario outputs |
| `archive/neural_runs/` | raw scores and `run.json` (seeds, config) for all 12 neural runs |
| `READING_RULES*.md`, `SCENARIO_METHOD.md`, `GPU_PLAN.md` | pre-committed rules and plans; `RESULTS.md` has full tables; `CLAUDE.md` is the original brief |

Not included: raw arXiv data and upstream's data (download them), and model weights (not kept).

## Environment
- Python 3.12+ per `pyproject.toml` (we used 3.14.10 on NixOS; the GPU VM used 3.10 and a manual `uv pip` install, bypassing the project metadata). Packages are pinned in `uv.lock` (CPU part) and `requirements.lock.txt` (includes torch);
  `uv sync --extra gpu` adds torch and transformers. On NixOS, `source env.sh` provides libstdc++ for compiled wheels; elsewhere it only sets `PYTHONHASHSEED=0`.
- Clone upstream at the pinned commit (not tracked here): `git clone https://github.com/benjamin-recht/wizard-boxer upstream && git -C upstream checkout 5558cb86128446937cf6598e227ea4d23d478eb6`.
  `era_cutoff/detector.py` imports `upstream/data_utils.py` (text normalization) and `scripts/generate_mirrors_or.py` imports upstream's mirror prompt.
- Hardware used: CPU part on 4 cores / 7 GB RAM (peak about 1.9 GB per process); neural part on one NVIDIA L4 (24 GB) in a Google Cloud `g2-standard-4` VM
  (16 GB RAM, 50 GB disk; peak about 10 GB GPU memory and 3 GB host RAM).

## Quick path: recompute the neural effects and the scenario from the archive (minutes, no data download)
```
uv sync && source env.sh   # run everything from the repository root
uv run python scripts/analyze_neural.py --mask on --runs archive/neural_runs     # writes data/results/neural_results_maskon.json
uv run python scripts/analyze_neural.py --mask off --runs archive/neural_runs
uv run python scripts/scenario.py archive/neural_runs                                # writes data/results/scenario.json
```
`archive/results/*.json` holds the computed results of the bag-of-words runs and `archive/results/*scores*.parquet` their raw scores; there is no standalone script for recomputing those effects
(the logic is in `scripts/run_pilot.py`, `run_rep13.py` and `run_years.py`, which retrain). `scripts/sensitivity_update_date.py` needs the eligible-paper index, which needs the raw arXiv data (next section).

## Full path, CPU part (about 1-1.5 hours)
1. `python scripts/download_data.py` (open-arxiv 2000-2021, about 0.9 GB into `data/raw`).
2. `bash scripts/restore_archive.sh` copies the archived splits and mirrors into `data/` (recommended). To regenerate mirrors instead: put `OPENROUTER_KEY=...` in `.env` (never commit it) and run
   `python scripts/generate_mirrors_or.py --all --budget 12 --workers 64` once per splits file (`--splits data/splits_rep13/assignments.parquet` for the replication). The original run cost about $13 for 65,000 mirrors.
   Models and provider pins may change over time, so regenerated mirrors will differ and results will shift accordingly.
3. `bash scripts/reproduce.sh`: tests, eligible-paper index, the four split builders (seeds 20260101-04), pilot, replication and year-by-year runs for both masking settings, top features.
Outputs go to `data/results/`; compare with `archive/results/`. BoW training is deterministic, so a re-run should match to numerical precision on the same platform; we did not test other platforms.

## Neural runs (GPU, about 4 hours and an estimated $4-5 on one L4)
1. Locally: `python scripts/export_gpu_bundle.py` builds `data/gpu_bundle` (about 126 MB: abstracts for the needed ids, mirrors for training pairs, assignments).
2. On the GPU machine: copy the repo (`git archive`), `upstream/data_utils.py` and the bundle contents into `data/`; `uv venv --python 3.10 .venv`; install torch (CUDA wheel matching the driver; we used cu128), `transformers`, `scikit-learn`, `pandas`, `pyarrow`, `numpy`.
3. `nohup bash scripts/neural_queue.sh &` runs the 12 runs (E and L, 3 samples, masking on/off), one after another: about 11 min training plus 10 min scoring each. Runs checkpoint every 200 steps and resume exactly.
4. `bash scripts/sync_runs.sh` (edit the SSH host alias) pulls `runs/*/scores.parquet` back; then run the three commands from the quick path with `runs` in place of `archive/neural_runs` and `python scripts/sensitivity_update_date.py`.
GPU nondeterminism means a re-run's logits may differ slightly from the archived ones; we did not test bitwise reproducibility.

## Script map
`rebuild_pool.py` (eligible index) - `build_splits*.py` (matched splits; the `_rep13` and `_years` builders exclude papers used earlier) - `generate_mirrors_or.py` (OpenRouter mirrors, resumable, budget-capped) -
`run_pilot.py`, `run_rep13.py`, `run_years.py` (BoW models, scores, effects, verdicts) - `top_features.py` (feature attribution) - `train_neural.py`, `neural_queue.sh`, `analyze_neural.py` (neural) -
`scenario.py`, `sensitivity_update_date.py` (exploratory) - `verify_arxiv.py`, `verify_mirrors.py`, `explore_pool.py`, `smoke_test.py`, `measure_memory.py` (checks done along the way).

## Seeds and fixed choices
Split seeds 20260101 (pilot), 20260102 (replication), 20260103 (BoW year sets), 20260104 (neural year sets). Bootstrap seed 0, 2,000 draws (1,000 in the sensitivity script). Logistic regression `random_state=1337`
(irrelevant for a deterministic solver). Mirror generation: temperature 0.7, round-robin over seven generators, provider pins in the script.

## License
MIT (see `LICENSE`). Upstream Wizard Boxer is MIT. The arXiv abstracts are not redistributed here; the AI mirrors are LLM outputs generated from public arXiv titles.
