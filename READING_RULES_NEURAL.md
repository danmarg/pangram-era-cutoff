# Reading rules for the neural (ModernBERT) experiment (agreed before any neural run is scored)

Approved design by the user on 2026-12-26 (ModernBERT only, one cutoff, 2017). Wording to keep: a positive result shows
that this training recipe can create the bias, not that Pangram has it. A null result from a replica does not clear Pangram.
Anything not listed here is exploratory and will be labelled so. Every planned run is reported, nulls included.

## Design
- E (early cutoff) = ModernBERT-base fine-tuned on human text 2010-17; L (control) = same recipe on 2014-21.
  They are the pilot's A and B document sets with the existing mirrors (8,000 pairs each, dev 800), 2 epochs, lr 3e-5,
  batch 16, max length 512, upstream recipe. Seeds 100*rep (E) and 100*rep+1 (L), recorded in each run.json.
- Runs: 2 arms x 2 masking settings x 3 training samples = 12 (masking on primary, off secondary).
- Calibration and old test: the pilot's 2016-17 sets (10,500 each). Year tests: 20,000 abstracts for each of 2018, 2019, 2020,
  2021 (`scripts/build_splits_years.py 20260104 20000 data/splits_years20k`), field x length matched, disjoint from all earlier splits.
- Thresholds set on each model's own calibration scores with no floor. Paired paper bootstrap (calibration resampled, 2000 draws).
- No hard-negative mining. ModernBERT's own pretraining text is shared by E and L and is a stated limitation.

## Primary measure
effect_y = [E(y) - E(old)] - [L(y) - L(old)] on FPR at the 1% threshold, for each year; the headline is 2021 (four years
after E's cutoff). Trend = slope of effect_y against year (pp per year).

## Verdicts (judged on each of the three training samples)
- **Cutoff effect:** the 95% interval of the 2021 FPR effect is above zero in all three.
- **No practically important effect:** the 2021 interval lies within +/-0.5 pp and the slope interval within +/-0.15 pp per year
  in all three, AND all three negative-control comparisons (E_i vs E_j, 2021 effect) have intervals covering zero.
- **Inconclusive:** anything else.
- Dose-response (reported beside the verdict): slope interval above zero in all three.
- If E and L rise by similar amounts, that text is harder, not a cutoff effect. Report AI recall by period if mirrors are scored.

## Exploratory (labelled as such)
0.1% threshold, standardised log-odds effect and its slope, top-token analysis, 2022 (pre-November) if added.
