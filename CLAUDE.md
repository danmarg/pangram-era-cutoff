# Era-cutoff experiment for AI-text detectors

## Goal

Pangram trains its human class only on pre-2022 text. Critics say it may therefore flag newer human writing as AI. This project tests the mechanism:

> If a detector's human training text stops at year X, does it wrongly flag more human text written about four years after X?

We use text from 2021 and earlier as the "future", because it is almost certainly not LLM-written.

**A positive result shows that this training recipe can create the bias. It does not show that Pangram has it. A null result from a small model does not clear Pangram.** Keep that wording in any write-up.

## Current phase: CPU only

- Domain: arXiv abstracts. Model: Wizard Boxer's bag-of-words detector (TF-IDF + logistic regression).
- Do not start neural training or rent a GPU until the "Done" list for this phase is met and the user agrees.
- Ask before spending money on an API. State the estimated cost first.
- Never print, commit or log API keys. Read them from `.env`, and keep `.env` out of git.

## Upstream code and data

- Code: https://github.com/benjamin-recht/wizard-boxer (MIT). Notes below are from commit `5558cb86128446937cf6598e227ea4d23d478eb6`. Pin it.
- Data: https://huggingface.co/datasets/brecht18/wizard-boxer-data (Parquet, mixed upstream licenses)
- arXiv source: Hugging Face `open-index/open-arxiv`, files at `data/YYYY/YYYY-MM.parquet`

Useful files:

| File | Use |
|---|---|
| `01_build_pool.py` | `iter_scientific` shows how abstracts are loaded and capped |
| `02_generate_mirrors.py` | Makes AI "mirrors" through Together AI; has `--budget`, `--seed`, resume |
| `03_train_bow.py` | CPU detector; the author reports about 1 hour for the full ~69k-pair sweep |
| `04_train_neural.py` | ModernBERT fine-tune, for the later phase |
| `data_utils.py` | Text normalization, pair loading, threshold calibration |

Mirrors join to human documents by `source_id` = human `id`.

## Known traps

Read from the code:

1. **Subject mix changes at 2018.** `iter_scientific` caps physics at 40% per year for 2000-2017 and 25% from 2018. Unmatched, this looks like language drift. Match on field.
2. **Too few documents per year.** By quota, the published pool has about 2,777 abstracts per year for 2000-2017 and 10,000 per year for 2018-2022. Pull more from the arXiv source.
3. **Published splits ignore year.** Do not reuse train/dev/golden as they are. Build new splits by year.
4. **Digit masking.** Upstream runs use `--mask-digits`, which hides years. Run with and without it.
5. **Threshold floor.** `calibrate_thresholds` never returns a threshold below 0.5. That can silently break matched false-positive rates. Write our own calibration without the floor.
6. **Bag-of-words training is deterministic.** Changing a model seed does nothing useful. Vary the training sample instead.
7. **Hard-negative mining can leak later text.** Skip mining in this phase. If added later, mine only within each model's date window.
8. **Released weights are unusable here.** They were trained on text up to October 2022.
9. **`04_train_neural.py` saves weights only at the end and has no seed option.** Fix both before the GPU phase.

Not yet verified; check these first:

- **Revised abstracts.** A 2021 paper may carry an abstract edited after ChatGPT's release. Look for version or update dates in the arXiv data. Prefer papers with no revision after 2021. If no such field exists, say so and find another source for it.
- Whether the year is the original submission year.
- How many existing mirrors cover arXiv abstracts from 2010-2021.
- Actual per-year counts (the numbers in trap 2 are inferred from quotas).

Other domains: web dates look like crawl dates, the news loader drops dates, and essays, reviews and fiction have no per-document dates.

## Design

**Two models, same recipe, equal size:**

| Model | Human training years |
|---|---|
| A (early cutoff) | 2010-2017 |
| B (control) | 2014-2021 |

- Sample evenly by year. Use the same field and length distribution in both models and in every test set.
- Start with 8,000 human/AI pairs per model.
- Use one mirror per human document and the same generator mix for both models. Overlapping 2014-2017 documents can share mirrors.

**Held-out human sets, never used in training by either model:**

| Set | Years | Size |
|---|---|---|
| Calibration | 2016-2017 | 10,500 |
| Old test | 2016-2017 | 10,500 |
| New test | 2021 | 10,500 |

Also hold out about 1,000 AI mirrors from each test period to check recall. Deduplicate across all sets by paper ID and normalized text.

**Procedure**

1. Pick each model's regularization `C` using a separate small dev set from inside its own training window. Never tune on test sets.
2. Set each model's threshold on the calibration set, at 1% and 0.1% false positives. The 1% point is primary; 0.1% has few events and is exploratory.
3. Score both test sets with both models.
4. Repeat with three independent training samples.
5. Run everything with digit masking on (primary) and off (secondary).

**Primary measure (difference in differences)**

    effect = [A(new) - A(old)] - [B(new) - B(old)]

Compute it for the false-positive rate at the 1% threshold and for the mean score in log-odds. Standardize log-odds by each model's spread on the calibration set, because the raw scales can differ. Get 95% intervals by bootstrapping papers, keeping each paper's A and B scores paired.

**Controls**

- **Positive control:** train a model on 2000-2005 and score the same tests. Expect a larger shift. If there is none, the setup may be too weak to interpret a null.
- **Negative control:** two models trained on different random samples from the same years. Expect an effect near zero.

**Replication after the pilot:** human text to 2013, tested on 2017, with a matching control. This avoids Covid-era vocabulary in 2020-21.

## How to read the results

Proposed defaults. Get the user's agreement and commit them **before** scoring any test set.

- **Cutoff effect:** the 95% interval for the false-positive effect is above zero in all three training samples.
- **No practically important effect:** the whole interval lies within +/-0.5 percentage points in all three samples, and the positive control worked.
- **Inconclusive:** anything else.
- If A and B rise by similar amounts on 2021 text, that text is simply harder. It is not a cutoff effect.
- If AI recall differs clearly between A and B, report it beside the main result.

Report every planned run, including nulls. Label any later analysis exploratory.

## Build order

1. Set up the environment, pin upstream, and record package versions.
2. Answer the "not yet verified" list. Report back before going further.
3. Write the date-based split builder with field and length matching. Test for: no overlap, correct year ranges, matched distributions.
4. Write calibration and analysis code. Test it on synthetic scores with a known effect and with no effect.
5. Smoke-test end to end on about 500 pairs.
6. Count missing mirrors and estimate cost. Upstream spent about $33 on roughly 60,000 mirrors, so expect cents per hundred. Check current Together AI prices and model availability, then ask the user.
7. Agree the reading rules, commit them, then run the pilot and controls.
8. List the word features that most push 2021 human text towards "AI" in A but not in B. Check whether they are topics (such as Covid) or style.

Stream or batch the downloads. Character n-gram features can use a lot of memory, so begin with `--max-word-features` and `--max-char-features` set, measure peak memory, then raise them. Use the same caps for A and B.

## Done for this phase

- One command reproduces the splits, models, scores and results table from fixed seeds.
- Split and analysis tests pass.
- Pilot and both controls are complete.
- A short results note covers the effect, intervals, recall, top features and limitations.

## Later: GPU phase

- Same splits and analysis with ModernBERT. Add checkpointing, resume and `--seed` first.
- Time one run before committing to the full set: 2 models x 2 masking settings x 3 seeds = 12 runs.
- ModernBERT's own pretraining may include text from after the cutoffs. Both models share it, but note it as a limitation.
- Then move to dated blogs, essays and opinion pieces, which matter most for real accusations. arXiv abstracts may not generalize to them.
- This design cannot measure people starting to write like chatbots. That needs verified human writing from 2025-26.

## Background evidence

- arXiv 2606.25152: a small detector trained on human text to 2010 fell from 85.9% to 73.4% correct on human abstracts between 2010 and 2020. Pangram was not in that test. On 2023 and 2025 abstracts, its estimates were close to those of a drift-resistant method.
- XDA Developers (December 2026): replica detectors learned to order texts by age, mostly from vocabulary. Changing only a year sometimes moved Pangram's score, but not consistently in one direction.
- Wizard Boxer v0.3.1 (neural): 0.225% false positives on held-out arXiv abstracts at threshold 0.5.

