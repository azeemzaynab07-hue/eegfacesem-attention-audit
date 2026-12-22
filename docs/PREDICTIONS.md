# Predictions and outcomes

Excerpt from my analysis notebook. Each prediction was written down before the run, with the date; outcomes and deviations were added after. Parts 1, 2 and 4 (a three-person pilot and a foundation-model comparison) are not part of this repository. "Our SVM" is the decoder in `facesem/decode.py`; the scripts in `analyses/` reproduce the numbers below exactly.

# Part 3 — the 30-person gate (predictions locked Nov 19, 2026, before running)
Design:
- All 30 people. Average reference, 32 channels. Trials whose previous face (same block, < 600 ms earlier) was a target are dropped.
- Per-person timing shift: lag = (that person's N170 peak - 170 ms), clamped to 0-100 ms. The N170 peak is the most negative side-back
  (P7 PO9 TP9 P8 PO10 TP10) point 150-320 ms in the average of ALL kept trials (no labels used).
- Early window = 50 + lag to 250 + lag ms; full window = 50 + lag to 650 + lag ms (capped at 900 ms).
- Cross-block attention-flip test as in Part 2: for each pair (female/male, blond/dark, smiles/nosmile, old/young), our SVM trained on one pole's blocks,
  tested on the other's, both directions; per-person score = mean AUC over the 4 pairs and 2 directions.
- Known answer first: with lag = 0, no trial dropping and the Part 2 window, persons 01-03 must reproduce the Part 2 early-window AUCs exactly.
GATE (decides whether reconstruction is run): early-window per-person scores, mean > 0.5 with one-sample t-test p < 0.05 (one-sided) AND at least 20 of 30 people > 0.5.
- G1 (Zaynab): the gate passes (face signal survives the attention flip in the early window).
Also saved for reconstruction: per person, per face, the mean early-window pattern for attended and ignored showings separately.
- Deviation (Nov 19, during the run, before any summary): persons 19 and 24 have FT9, Oz, FT10 instead of PO9, Iz, PO10 (their benchmark loader takes
  the first 32 channels by position, so it mixes electrodes across people). For these two, the N170 timing cluster uses the side-back channels they have
  (P7, TP9, P8, TP10). Decoding is within person on that person's own 32 channels, so it is unaffected.

## Outcomes, Part 3 (Nov 19; all 30 people; results/flip/)
- Known answer PASSED (persons 01-03 reproduce Part 2 early AUCs exactly, difference 0).
- G1 NOT HELD — GATE FAILED: early-window attention-flip score 0.499 (one-sided p = 0.58), above 0.5 in 12 of 30 people.
  No face-attribute signal survives the attention flip, even with 30 people, per-person timing and post-target trials removed.
- Full window: 0.393, below 0.5 in 30 of 30 people: the late response tracks attention, and flips with it, in everyone.
- Timing estimate hit the 100 ms cap in 14 of 30 people (no clear side-back minimum in 150-270 ms), so the per-person window is uncertain for them.
- Decision (pre-registered): reconstruction on EEGFaceSem is not run. Face-level early-window means were saved anyway (faces_sub-XX.npz).


# Part 5 — balanced 2 x 2 face test (prediction locked Nov 19, 2026, before running)
Design: all 30 people. Pool the two blocks types of a pair (e.g. female + male blocks). Label = the face's pole (female/male), so in each class about 30% of trials
are attended and 70% ignored: attention can't predict the label (face pole = attention XOR block, which a linear decoder can't use).
Trials after a target dropped (leak). Our SVM, 32 channels. Folds = block hold-out (fold k tests the k-th block of BOTH tasks; 4 folds).
Windows: full = 50 + lag to 650 + lag ms (primary), early = 50 + lag to 250 + lag ms; lag per person from Part 3 (results/gate30).
Controls: (i) shuffled face labels within each block -> about 0.5; (ii) positive control: attended vs ignored on the same pooled trials, faces balanced -> well above 0.5.
RULE: female vs male, full window, mean AUC over 30 people > 0.5 with one-sided t-test p < 0.05 = a face signal. The other three pairs are reported as secondary.
- B1 (Zaynab): above chance (rule met).

## Outcomes, Part 5 (Nov 19; all 30; results/balanced/summary.json)
- B1 HELD (rule met): female vs male, full window, attention balanced: mean AUC 0.585, above 0.5 in 29 of 30, p < 1e-10. Shuffled-label control 0.492; attention positive control 0.699.
- Other pairs, full window: blond/dark 0.550 (28/30), smiling/not 0.565 (26/30), old/young 0.545 (29/30); shuffled 0.50-0.51.
- Early window (50 + lag to 250 + lag ms): female/male 0.549 (27/30), blond/dark 0.529, smiling 0.536, old/young 0.525 (19/30); all p < 0.002.
Reading: face-attribute information IS present in single trials, at about a third of the size of the attention signal. Decoders trained where attribute and attention go
together learn attention (Part 3 flip test: below chance in 30/30), which hid it. Caveats: (1) "female vs male" here is stimulus information, possibly low-level image
differences (hair, contrast), not abstract gender; (2) faces repeat, so the same face can be in training and test folds, which can inflate stimulus decoding.
Part 3's gate (the flip test) failed as pre-registered; whether reconstruction should use attention-balanced training is a new decision, to be made with Zaynab.

# Part 6 — is the balanced female/male signal real face information? (predictions locked Nov 19, 2026)
Same pooled female + male blocks, attention balanced, post-target trials dropped, our SVM, 32 channels, all 30 people.
- H (held-out faces): folds split by face identity (GroupKFold, 4 folds, by image id), so no test face was seen in training; full window (lag-corrected).
  Rule: mean AUC > 0.5, one-sided p < 0.05. Drop vs Part 5 (0.585): "small" if <= 0.03.
- T (time course): 50 ms windows starting every 25 ms from -100 to 600 ms after each person's delay correction (lag from Part 3), face-held-out folds.
  Group t-test vs 0.5 per window (one-sided), Benjamini-Hochberg FDR q < 0.05 across windows. Onset = centre of the first of two consecutive significant windows.
  Pre-stimulus windows serve as a check (should be at chance).
Predictions (Zaynab):
- H1: stays above chance with a small drop (<= 0.03).
- T1: onset 130-250 ms (N170 range), not before 130 ms.

## Outcomes, Part 6 (Nov 19; all 30; results/heldout_faces/)
- H1 HELD: with test faces never seen in training, female vs male (attention balanced) = 0.593, above 0.5 in 30 of 30, p = 9e-12; no drop vs Part 5 (0.585). Not memorised faces.
- T1 NOT HELD: onset 75 ms after delay correction (first of two consecutive FDR-significant 50 ms windows); above chance from about 75-100 ms through the whole epoch;
  pre-stimulus windows at chance (0.498-0.503). Early onset points to low-level image differences contributing. Caveat: in the 14 people whose delay hit the 100 ms cap,
  the correction may be too large, which would make the onset look earlier than it is.
## Exploratory (not predicted)
- The NEXT face's pole is anti-correlated with the current label (r = -0.30, range -0.37 to -0.16), because targets never follow targets. So decoding after about 500 ms
  partly reads the next face, and Parts 5-6 full-window scores include some of it. Window ending before the next face (50 + lag to 450 + lag ms), held-out faces:
  0.567, above 0.5 in 27 of 30, p = 3e-9. The face signal is real without the next face.
