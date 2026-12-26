# GPU phase plan (draft for approval; nothing rented, nothing run)

Purpose: test the temporal-drift mechanism with a neural detector trained under an early human-text cutoff, as a closer
(but still not Pangram) proxy. Wording to keep: a positive result shows the recipe can create the bias, not that Pangram has
it; a null from a replica does not clear Pangram.

## What the preview told us (BoW, `READING_RULES_YEARS.md`)
FPR effect at 1% by year (pp, A trained 2010-17 vs B 2014-21, masking on, 3 replicates): 2018 +0.12 to +0.17, 2019 +0.09 to
+0.16, 2020 +0.20 to +0.26, 2021 +0.24 to +0.36. Slopes +0.03 to +0.09 pp/yr, mostly intervals including zero (verdict: inconclusive on;
"no practically important trend" off, by a hair). The standardised log-odds effect does grow clearly with year
(about +0.015 in 2018 to +0.04-0.05 in 2021, slope +0.007 to +0.011 SD/yr, intervals above zero). So: mean shift grows with distance
from the cutoff; the 1% FPR tail effect is small. Implication: with 10,000 documents per year the 1% FPR intervals are
about +/-0.25 pp, too wide to see an effect this size. The neural run should use larger test sets (20,000 per year,
no mirrors needed) and report the log-odds effect alongside FPR.

## Design (same splits logic and analysis code as the pilot)
- Models: E = human training text 2010-2017 ("early", cutoff 2017); L = 2014-2021 (control). 8,000 pairs each, same
  field/length matching, same mirrors (already generated; no API spend).
- Tests: calibration + old 2016-17; per-year 2018, 2019, 2020, 2021 (2022 up to October only if downloaded; exploratory).
- Measures: per-year DiD on FPR at 1% and 0.1%, standardised log-odds, slope vs year; negative control (E vs E').
- Second cutoff (2013): dropped by decision on 2026-12-26 (the BoW preview already covers dose-response; revisit only if the neural effect is clear).
- Runs: 2 models x 2 masking x 3 training samples = 12 per backbone, as in CLAUDE.md.
- Reading rules to be written and committed before any scoring, as for the pilot.

## Backbone (decided 2026-12-26: ModernBERT only, to keep cost down)
Primary: upstream's ModernBERT-base fine-tune (149M encoder, mean-pooled binary head). It is the recipe we are replicating
and costs least. Pangram 4 itself is a causal open-weight sparse mixture-of-experts language model (size not stated) with adapters, token-level heads
and 512-token windows (per its model card); an encoder cannot copy that. If budget allows, add one small causal LM with a
LoRA adapter and a linear head as a second backbone (architecture closer to Pangram's), run on 3 samples with masking on only.
Both backbones saw post-2017 text in their own pretraining; this is shared by E and L and must be listed as a limitation.

## Engineering before renting (CPU-testable)
1. Own training wrapper that reads our `assignments.parquet` and mirrors (no jsonl conversion by hand), same `normalize()`.
2. `--seed` (data order, init of the head, dropout) and per-run seed recorded in outputs.
3. Checkpoint every N steps (model, optimizer, scheduler, RNG state) and resume; upstream saves weights only at the end.
4. Write raw logits for every test set to parquet (no 0.5 floor; use `era_cutoff.analysis`).
5. Smoke test on CPU with ~64 pairs and a tiny backbone; unit test that resume reproduces an uninterrupted run.
6. No hard-negative mining (trap 7).

## Time and cost (rough; to be replaced by a measurement)
Unmeasured. Guess: one ModernBERT-base run (16,000 texts x 2 epochs, 512 tokens) takes tens of minutes on a single
24-48 GB GPU, plus scoring about 130,000 texts. At roughly $0.5-1.5 per GPU-hour, 12 runs would be on the order of $10-40;
the causal-LM backbone would cost several times more per run. First step after approval: rent a GPU for about an hour,
time ONE run and report the measured time and the total before running the other 11.

## Status 2026-12-26: items 1-5 of the engineering list done (28b1749, plus reading rules, analysis script and 20k-per-year tests); GPU not yet rented.

## Decisions needed from you (the first two are answered)
1. Approve building the engineering items above (free, CPU only).
2. Approve renting a GPU for the timing run, after I give the exact provider and price.
3. Backbone: ModernBERT only, or ModernBERT plus one causal LM; and EmbeddingGemma-style encoders are an alternative choice.
