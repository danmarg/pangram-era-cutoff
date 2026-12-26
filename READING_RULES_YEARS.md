# Reading rules for the year-by-year BoW preview (agreed before any year test set is scored)

Approved by the user on 2026-12-26 as a free preview, to size the later neural experiment. No API spend.
Wording to keep: a positive result shows the recipe can create the bias, not that Pangram has it; a small-model null does
not clear Pangram.

## Design
Same models as the pilot (A_r trained 2010-17, B_r trained 2014-21, r = 1..3, same documents and mirrors, masking on
primary, off secondary), retrained deterministically. Calibration set and old test set = the pilot's (2016-17).
New test sets: 10,000 human abstracts for each of 2018, 2019, 2020, 2021 (`scripts/build_splits_years.py`, seed
20260103, field x length matched, disjoint from every earlier split). The 2021 set is a fresh draw, so it differs
slightly from the pilot's.

## Measures
- Per year y: effect_y = [A(y) - A(old)] - [B(y) - B(old)] on FPR at the 1% threshold set on each model's own
  calibration set; paired bootstrap, calibration resampled (2000 draws).
- Trend: slope of effect_y against year (pp per year), with the same bootstrap.
- Exploratory: standardised log-odds effect and its slope; 0.1% threshold is not used (too few events).

## Verdicts (on each of the three training samples)
- **Dose-response present:** the 95% interval of the FPR slope is above zero in all three.
- **No practically important trend:** the slope interval lies within +/-0.15 pp per year in all three.
- **Inconclusive:** anything else.
- Per-year effects are reported in full whatever the verdict. B was trained on 2018-21 and A was not, so years since
  A's cutoff is the dose; this preview cannot separate "distance from cutoff" from "calendar year".
