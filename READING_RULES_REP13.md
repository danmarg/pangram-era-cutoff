# Reading rules for the 2013 -> 2017 replication (agreed before any replication test set is scored)

User approved the design and the "Reuse" option on 2026-12-26. Reading rules are those of READING_RULES.md, restated
for this design. Anything not listed is exploratory and will be labelled so. Every planned run is reported, nulls included.

Wording to keep in any write-up: a positive result shows that this training recipe can create the bias, not that
Pangram has it. A null result from a small model does not clear Pangram.

## Design
- A' = human text 2006-2013. B' (control) = 2010-2017 = the pilot's A models (same documents and mirrors).
  A' = pilot A's 2010-13 documents + new 2006-09 documents. Equal size (8,000 pairs), same recipe, 3 replicates.
- Calibration and old test: 2012-13 (10,500 each). New test: 2017 (10,500). All drawn from papers the pilot never used.
- Same length bins, field x length mix, exclusions, mirror generators (fresh mode) and ASCII/English preprocessing as the pilot.
- Splits: `scripts/build_splits_rep13.py`, seed 20260102. No positive control.

## Primary measure
effect = [A'(2017) - A'(2012-13)] - [B'(2017) - B'(2012-13)] on FPR at the 1% threshold set on each model's own
calibration set; paired paper bootstrap with calibration resampled. Masking ON primary, OFF secondary.
Exploratory: 0.1% threshold; standardised log-odds effect; top-feature analysis.

## Verdicts (on each of the three training samples)
- **Cutoff effect:** the 95% interval is above zero in all three.
- **No practically important effect:** every interval within +/-0.5 pp in all three, AND all three negative-control
  comparisons (A'_i vs A'_j) have intervals covering zero. (No positive control exists in this design.)
- **Inconclusive:** anything else.
- If A' and B' rise by similar amounts on 2017 text, that text is simply harder: not a cutoff effect.
- Report AI recall by period beside the main result.
- The replication is judged on its own and shown beside the pilot; the two are not pooled into one verdict.
