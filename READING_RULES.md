# Reading rules (agreed before any test set was scored)

Agreed by the user on 2026-12-25, in conversation, before any test set had been scored.
Any analysis not listed here is exploratory and must be labelled so. Every planned run is reported, including nulls.

Wording to keep in any write-up: a positive result shows that this training recipe can create the bias,
not that Pangram has it. A null result from a small model does not clear Pangram.

## Primary measure
Difference in differences, effect = [A(new) - A(old)] - [B(new) - B(old)], on the false-positive rate at the
1% threshold set on each model's own calibration set. 95% intervals from a paired paper bootstrap
(calibration set resampled too). Digit masking ON is primary; OFF is secondary.

Exploratory (reported, not used for the verdict): the 0.1% threshold, and the effect on mean log-odds
standardised by each model's SD on the calibration set.

## Verdicts (judged on each of the three independent training samples)
- **Cutoff effect:** the 95% interval for the FPR effect is above zero in all three samples.
- **No practically important effect:** the whole 95% interval lies within +/-0.5 percentage points in all three
  samples, AND the positive control worked.
- **Inconclusive:** anything else.

## Positive control worked
The model trained on 2000-2005 (one replicate only), compared against B in the same way, has a 95% FPR-effect
interval above zero AND a point estimate larger than model A's in that same sample (replicate 1).

## Other readings
- If A and B rise by similar amounts on 2021 text, that text is simply harder. It is not a cutoff effect.
- If AI recall differs clearly between A and B, report it beside the main result.
- Negative control: the three A replicates are compared against each other (A vs A'), expected effect near zero.

## Fixed design choices
- Papers with any arXiv version created on/after 2022-11-01 are excluded (user decision).
- Mirror mode: `fresh` only.
- Splits: `scripts/build_splits.py`, seed 20260101. Positive control is uneven by year (cs is scarce in 2000), see manifest.
