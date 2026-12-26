# Scenario extrapolation to Pangram's false-positive rate (method fixed before the neural E-vs-L results were examined)

Status: EXPLORATORY and ILLUSTRATIVE. This is a what-if calculation, not an estimate of Pangram's real bias and not a proven
upper bound. Required wording: a positive result shows that this training recipe can create the bias, not that Pangram has it;
a null from a replica does not clear Pangram.

## Assumptions the user asked us to use (to be stated next to every number)
(a) Annual temporal drift in language is roughly constant across 2013-2022 and 2022-2026 (log-linear in years since cutoff).
(b) Pangram has tried to correct for drift, so a replica without such corrections should overstate its bias.
Challenges to record: (a) post-2022 human writing may also shift because people adopt chatbot-like style, which this design
cannot measure, and arXiv drift is partly topic drift (machine-learning vocabulary) that may not carry to other domains;
(b) is untested, and the replica's domain (arXiv abstracts), data size (8,000 pairs) and architecture (ModernBERT, not Pangram's causal sparse mixture-of-experts backbone with LoRA adapters) differ from Pangram's, so the direction of the error is unknown.

## Calculation
1. From the neural runs, for each training sample r and masking setting: relative effect
   rho_r = [FPR_E(2021)/FPR_E(old)] / [FPR_L(2021)/FPR_L(old)] at the 1% calibration threshold (ratio of ratios, so the
   "harder text" rise shared by E and L cancels), with a paired bootstrap 95% interval. 2021 is 4 years after E's cutoff.
2. Per-year scaling under assumption (a): rho(g) = rho ** (g/4) for a gap of g years. Scenarios g = 1, 2, 4, 8 years.
3. Apply to Pangram 4's published baseline, FPR_0 = 0.0041% (41 per 1,000,000 human FineWeb examples, 95% CI 0.0032-0.0050%;
   Pangram 4 model card, at its production operating point; English FineWeb, years not stated). Scenario FPR = FPR_0 * rho(g).
   Also show domain baselines from the model card (Academic Writing 0.019%, Poetry 0.078%, Recipes 0.049%).
4. Bracketing alternative, reported only to show why the scaling choice matters: additive scaling (add the measured absolute
   pp effect at 1% to the baseline) is NOT transferable to a 0.004% operating point and would overstate wildly; the relative
   (multiplicative) version is the primary scenario. A tail-shape version (shift in standardised log-odds applied at Pangram's
   operating point) needs the score distribution's tail and is not attempted.
5. Report the range across the three training samples and both masking settings, and say what each assumption does to it.
6. Caveats to print with the table: baseline and replica are measured on different domains and thresholds; rho is measured at
   a 1% operating point (about 100 events per set) and is extrapolated to a 0.004% operating point (about 1 in 24,000);
   Pangram's data may be refreshed so its real gap could be shorter; the calculation says nothing about chatbot-style human writing.
