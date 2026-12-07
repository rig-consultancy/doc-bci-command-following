# Implementation details (command-following module, conference paper)

This note gives the settings of the code (`src/o4/mi.py`, `step05`–`step08`, `stepB1`, `stepB2`). The paper gives a short version.

## Recording references
- **OpenBMI:** recorded against a nasion reference, ground at AFz (Lee et al. 2019).
- **BCI IV-2a:** recorded monopolarly, left mastoid reference and right mastoid ground (Tangermann et al. 2012).
- **DoC dataset:** the EDF channels labelled `C3` and `C4` are used as stored. All 41 unique files contain them; 9 files also contain earlobe derivations (`C3:A2` and/or `C4:A1`), which are not used. The files do not state the reference of the plain channels; the dataset paper reports earlobe (A1/A2) reference electrodes.
- **No re-referencing** (no common average) is applied in any dataset, so the detector sees the same kind of signal in every dataset and with every montage.

## Filtering and epochs
1. **Resampling:** `scipy.signal.resample_poly` to 250 Hz. It applies its own anti-aliasing FIR. The DoC data (128 Hz) are upsampled.
2. **Band-pass:** `scipy.signal.firwin(251, [8, 30], pass_zero=False, fs=250)`, a Hamming window.
   - The gain is 0.5 (−6 dB) at 8 Hz and at 30 Hz.
   - The transition width is about 3.3 Hz.
   - It is applied with `filtfilt`, forward and backward (zero phase). The total gain at the cutoffs is then 0.25 (−12 dB).
3. **Order:** filtering is applied to the **continuous** recording before epoching. Epochs therefore have no filter edge effects; only the recording ends do.
4. **Epochs:** 0.5–2.5 s after the cue, linear detrend per epoch and channel.
5. **Rejection:** an epoch is rejected if its peak-to-peak amplitude is above 150 µV in any channel of the montage in use.

## Detector
- **CSP:**
  - Per-trial covariance normalised by its trace, then averaged per class.
  - Generalised eigendecomposition `eigh(C1, C1 + C2)`.
  - 1 filter from each end for 2 channels; 3 from each end for 6 or more channels.
  - Features: log-variance.
- **LDA:** `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`, i.e. analytic Ledoit–Wolf shrinkage.
- **Fitting:** everything that learns is fitted on the training trials of one person only.

## Permutation tests
- **Trial-wise:** B = 1000 permutations of the test labels, with the detector output fixed.
  - Each permutation is drawn independently with `numpy.random.Generator.permutation` (PCG64), so permutations may repeat.
  - p = (1 + #{AUC_perm ≥ AUC_obs}) / (B + 1).
  - A permutation keeps the class counts.
- **Block-wise (O4.B1):** the same, but whole-block labels are permuted among the test blocks.
- **Exact block-wise (O4.B2):**
  - Uses every assignment of the observed number of "right" blocks to the test blocks: 184,756 for blocks of 5, 252 for blocks of 10.
  - p = #{AUC ≥ observed} / #assignments.
- **Validity:**
  - With random pseudo-command order (primary design) the trial-wise test is a randomization test.
  - With alternating blocks only the starting class is random. The block-wise test then assumes that the block outputs are exchangeable without command-following, so slow non-stationarity can violate it.

## Seeds
- Master seed `20261020` (frozen protocol).
- **OpenBMI participant sN:** `20261020 + 1000·N`; shuffled-label null `+ 7`.
- **DoC recording PN:** `20261020 + 500000 + N`, used for the segment draw and the primary labels.
- **Blocked design (O4.B1):** label rng `+ 1 + b`, permutation rng `+ 7 + b`.
- **Repeated label sets (O4.B2):** set k uses `+ 3000000 + 1000·k`, and permutations `+ 7` on top of that.
- **Patient-cluster bootstrap of the pooled O4.B2 rate:** 10,000 samples, seed `20261206` (`paper_acct2027/posthoc_cluster_ci.py`).

## Train / test separation
- **OpenBMI:**
  - Within-session: train on the offline phase, test on the online phase.
  - Cross-session: train on all 200 session-1 trials, test on the session-2 online phase.
  - Cumulative: train on session 1 plus the session-2 offline phase (300 trials), test on the same session-2 online phase.
  - The session-2 online test trials are never used for training.
- **BCI IV-2a:** train on day 1, test on day 2.
- **DoC:** 200 non-overlapping 4-s segments, time-sorted. The first 100 are training and the last 100 are test, so every training segment is earlier in the night than every test segment.
- **Filter boundaries:**
  - OpenBMI phases and BCI IV-2a runs are separate recordings, each filtered on its own, so no filter context crosses from training to test.
  - In DoC EEG the whole night is filtered once, before segments are cut and before any (pseudo-)label exists.
  - The 251-tap filter applied forward and backward reaches ±1.0 s; the 128-to-250 Hz resampling filter extends this to ±1.08 s in DoC EEG (impulse check, `paper_acct2027/posthoc_filter_support.py`). Epochs are 0.5–2.5 s inside 4-s segments.
  - At the train–test boundary the last training and first test segments are adjacent in 4 of 37 recordings (`paper_acct2027/posthoc_boundary.py`).
  - Validation (`posthoc_timing.py`, `posthoc_filter_support.py`): the two analysis epochs closest to the boundary are at least 2.0 s apart in every recording (median 72 s). In the worst case they depend on at most 0.16 s of common raw EEG, lying between the epochs and only at the far tails of the filters; with white-noise input it contributes 1e-13 of the test-epoch variance. Pseudo-labels are random and independent of the EEG, so no label information can pass. Gap between the boundary segments: 0–490 s (median 70 s).

## Timing of the DoC pseudo-trials
- Segments are spread across the whole recording (4.0–6.0 h); median gap between consecutive segments 69 s.
- Blocks are formed from consecutive segments in time order. A block spans a median of:
  - 6.7 min for b = 5;
  - 15.2 min for b = 10;
  - 86.8 min for b = 50.
- Per recording: `results/paper_tables/pseudo_trial_timing.csv`.

## Rejected epochs
- Epochs above 150 µV peak-to-peak are removed from training and test sets before fitting and testing.
- In the blocked designs a block keeps its label with fewer trials. The exact block-wise test enumerates assignments of the observed number of "right" blocks using the actual block sizes, so balance is kept at block level; trial counts per class can differ by the rejected epochs.
- In the DoC data 6 epochs were rejected in total, at most 2 per recording.

## Cohort check
`paper_acct2027/cohort_check.py` compares the published DoC cohort (Nekrasova et al. 2020, Table 1, PMC8041117) with the file names. That table is under CC BY-NC-ND and is **not redistributed** here. Transcribe it from PMC into `paper_acct2027/tables/nekrasova2020_table1.csv` with the columns `case, age, sex, aetiology, months_since_injury, state, outcome`.
