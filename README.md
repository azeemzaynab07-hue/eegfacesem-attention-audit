# Is a face decoder reading the face? An attention audit of EEGFaceSem

EEGFaceSem ([Ma et al., 2026](https://arxiv.org/abs/2611.10781)) is a public EEG benchmark in which 30 people watch GAN faces in a fast stream (500 ms each) and silently look for one attribute, such as female faces. Decoders separate targets from non-targets well, and the benchmark presents this as decoding face semantics.

This repository tests whether those decoders read the face or the participant's attention.

![Results](figures/main.png)

## The design problem

The decoding label is "target", and what counts as a target is set by the task. Each task has a partner with the opposite target: in a female-target block, female faces are attended and male faces ignored; in a male-target block, the reverse. So attribute and attention are confounded within a block, but across a pair of blocks they form a hidden 2 × 2:

| | Female-target block | Male-target block |
|---|---|---|
| Female face | attended | ignored |
| Male face | ignored | attended |

That table is what makes the three tests below possible.

## Three tests

All tests use one decoder (per-pattern normalisation and a linear SVM, C = 1), within each person, on 32 channels. Trials that follow a target are dropped, because the target's late response spills into the next epoch. Windows are shifted per person by an estimated display delay (see Limitations).

1. **Flip test** (`analyses/flip_test.py`). Train female vs male in female-target blocks, test in male-target blocks, and the reverse. A face decoder should keep working; an attention decoder should invert.
2. **Balanced test** (`analyses/balanced.py`). Pool each pair of blocks and label trials by the face. Each class is then about 30% attended and 70% ignored, so attention cannot predict the label. Folds hold out whole blocks. Controls: labels shuffled within block, and attention itself.
3. **Held-out faces** (`analyses/heldout_faces.py`). The balanced test again, with folds split by face identity so no test face was seen in training. Also run on a window that ends before the next face appears, and as a time course.

## Results (30 people, female vs male)

| Test | Mean AUC | People | p |
|---|---|---|---|
| Flip test, full window | 0.39 | 30 of 30 below 0.5 | 1e-13 (below) |
| Flip test, early window (50 to 250 ms) | 0.50 | 12 of 30 above 0.5 | 0.58 |
| Balanced | 0.585 | 29 of 30 above 0.5 | 1e-10 |
| Balanced, shuffled labels | 0.49 | | |
| Balanced, attention (target vs not) | 0.70 | | |
| Balanced, held-out faces | 0.593 | 30 of 30 above 0.5 | 9e-12 |
| Held-out faces, window ends before next face | 0.567 | 27 of 30 above 0.5 | 3e-9 |

Other attribute pairs in the balanced test: blond vs dark hair 0.550, smiling vs not 0.565, old vs young 0.545. Signal onset in the time course: 75 ms (first of two consecutive FDR-significant 50 ms windows).

**Reading.** Decoders trained where attribute and attention go together learn attention: when attention flips, they invert in every participant. Face-attribute information is present in single trials once attention is balanced, but it is less than half the size of the attention signal (0.085 vs 0.199 above chance).

## Limitations

- **Early onset.** Face information appears from about 75 ms, early enough that part of it is likely low-level image differences (hair, contrast) rather than face perception.
- **Delay correction.** Each person's windows are shifted by (N170 latency − 170 ms), clamped to 0 to 100 ms. The estimate hit the 100 ms cap in 14 of 30 people, so their correction may be too large, which would make the onset look earlier than it is.
- **The next face.** Because targets never follow targets, the next face's attribute is anti-correlated with the current one (r = −0.30). Full-window scores therefore partly read the next face; the window that ends before it still gives 0.567.
- **Channels.** Participants 19 and 24 have FT9, Oz, FT10 in place of PO9, Iz, PO10. Decoding is within person, so this only affects their delay estimate.

## Predictions

Every test had a written prediction before it was run, and some failed. For example, I predicted the face signal would start in the N170 range (130 to 250 ms); it started at 75 ms. See [docs/PREDICTIONS.md](docs/PREDICTIONS.md).

## Reproduce

```bash
pip install -r requirements.txt
./download_data.sh            # about 8 GB, into ./data
./run_all.sh                  # about 6 minutes on a laptop CPU
```

Results go to `results/` (one JSON per person plus a summary per test) and the figure to `figures/main.png`. To use data you already have, set `EEGFACESEM_DATA=/path/to/folder/with/XX-epo.fif`.

The refactored code was checked against the original analysis run: all 30 people reproduce every reported number exactly (`analyses/check_against_record.py`).

## Credits

Data: EEGFaceSem, Ma, Spapé, Davis & Ruotsalo (2026), CC BY 4.0. The decoder's normalisation follows the pairwise face-decoding method of Shoura et al. (2025, *Frontiers in Human Neuroscience*). Code: MIT licence.
