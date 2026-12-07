# Objective 4: deviations (D), corrections (C) and clarifications (K)

## D1 (2026-10-20): objective wording is informal
**What:** the protocol uses this O4 wording, chosen by the user on 2026-10-20: "To develop an interpretable,
BCI-oriented neurorehabilitation framework that combines EEG biomarkers (from Objective 2) with the Objective-3
predictive models, to support assessment and rehabilitation decisions for patients with disorders of consciousness".
**Why:** the user said the proposal objectives were revised from an earlier motor-imagery version (seen on a proposal
slide on 2026-10-20) to the DoC version. The verbatim revised O4 sentence has not yet been supplied.
**Effect:** none on the analyses. When the verbatim wording arrives, it is compared with
`objective_wording.proposal_traceability`, and any gap is logged here.

## K1 (2026-10-20, O4.01): OpenBMI reference montage listed explicitly
The protocol names "20 OpenBMI sensorimotor channels used by the dataset authors". O4.01 fixes them as FC5, FC3, FC1,
FC2, FC4, FC6, C5, C3, C1, Cz, C2, C4, C6, CP5, CP3, CP1, CPz, CP2, CP4, CP6 (Lee et al. 2019). Reference montage only.

## K2 (2026-10-20, O4.01): source of the clean-window counts for rule R0
Rule R0 uses the O2 clean-window counts in `objective2_eeg_features/outputs/o2_03_doc_window_counts.csv` (C3-C4
derivation) and the Objective-1 rule D6 threshold (>= 20 clean 30-s windows). The file is not in an O2 checksum list,
so O4.01 records its SHA-256 in `outputs/o4_01_input_manifest.csv`.

## K3 (2026-10-20, O4.01): the O3 handover feature columns are contributions, not values
**Found by O4.01:** the first run failed the check "handover index equals O2 frozen matrix" (max |diff| 5.76). The
columns named after features in `O3_per_patient_handover.csv` (e.g. `rel_alpha__C3-C4`) are exactly the O3.08
per-patient contributions (`outputs/o3_08_per_patient_contributions.csv`; standardised coefficient x standardised value),
not raw feature values. `objective3 docs/HANDOVER_O4.md` describes them wrongly ("the 9 FS1 feature values;
per-feature contributions (`contrib_*`)"; no `contrib_*` columns exist).
**Resolution:** the Module-1 index value is taken from the frozen O2 matrix (`O2_feature_matrix_labelled.parquet`,
already a protocol input); only the probabilities are taken from the handover. O4.01 now checks that the
feature-named handover columns equal the O3.08 contributions. The first-run state is kept in the O4.01 review.
No protocol value changes. The O3 handover description needs a correction in the O3 repository (pending user approval).

## K4 (2026-10-20, O4.02): how the cohort percentile is computed
The protocol asks for "its percentile within the whole 38-patient cohort" without a formula. O4.02 uses the mid-rank
percentile, 100 x (rank - 0.5) / 38, with tied values sharing their average rank. The diagnosis is not used.

## K5 (2026-10-20, O4.03): when the log scale "applies"
The protocol says "MDC on log scale if the differences scale with the mean" without a test. O4.03 always reports
the log-scale values and marks them as applicable when the absolute half-night difference rises with the mean
(Spearman correlation, p < 0.05). The linear-scale MDC95 stays primary.

## K6 (2026-10-20, O4.04): how the detection curve is simulated
The protocol asks for "1000 simulations per size" without saying what varies. Adding a fixed change to a fixed set of
pairs is deterministic, so O4.04 (a) reports increases and decreases separately, (b) simulates a decrease only for
patients whose second-half value stays above 0 (relative power cannot be negative; the feasible n is reported), and
(c) uses 1000 bootstrap resamples of patients for the 95 % interval of each detection proportion. The change unit is the
full-sample MDC95 from O4.03; each patient is judged against its leave-one-out MDC95.

## K7 (2026-10-20, O4.05): Module-2 implementation details the protocol leaves open
- Band-pass: FIR, 251 taps (1 s at 250 Hz), Hamming window, applied forward and backward (zero phase), on the
  continuous recording of each phase after resampling (`scipy.signal.resample_poly`, 1000 -> 250 Hz).
- Cue onsets: OpenBMI `t` (samples at 1000 Hz); epoch 0.5-2.5 s after the cue (500 samples), linear detrend per trial.
- Amplitude rejection (150 microvolt peak-to-peak) uses the channels of the montage being evaluated.
- A participant is evaluable only if each phase keeps >= 10 trials per class; others are reported, not counted.
- CSP: class covariances are the means of trace-normalised trial covariances; generalised eigenproblem
  C_left w = lambda (C_left + C_right) w; features log(variance). LDA: `solver="lsqr", shrinkage="auto"` (Ledoit-Wolf).
- Secondary detector: Welch power (1-s segments), mean log power 8-13 Hz and 13-30 Hz per channel, standardised,
  L2 logistic regression with C = 1 (no tuning).
- Positive class for the AUC: "right"; the permutation null shuffles the test labels with the detector fixed.
- Per-participant permutation seed = 20261020 + 1000 x participant number.

## K8 (2026-10-20, O4.06): DoC null data details
- All 42 DoC recordings are used (no labels are needed for a false-alarm test); the 38-patient primary subset is
  reported too.
- Channels: the unlabelled C3 and C4 signals (device common reference), which exist in all 42 EDFs at 128 Hz. They are
  converted to microvolt and pass through the same pipeline as OpenBMI (resampled to 250 Hz, i.e. by 125/64).
- "Clean O1/O2 windows" means the 30-s units listed by Objective 2 (`o2_03_doc_windows.parquet`) for BOTH the C3 and
  the C4 derivation and not clip-excluded. Window start = `start` / 128 s. The file's SHA-256 is recorded in O4.06.
- 200 non-overlapping 4-s segments (7 per 30-s window) are drawn at random; sorted in time, the first 100 are the
  training phase and the last 100 the test phase, each with 50/50 random pseudo-commands; pseudo-cue at the segment
  start. Seed per patient = 20261020 + 500000 + patient number.

## K9 (2026-10-20, O4.08): the personalisation scenarios
The protocol names "OpenBMI session 1 -> 2, personalisation scenario". O4.08 defines it as follows. The test set is
always the session-2 online phase (as in O4.05). The training set is:
- (a) all 200 session-1 trials ("cross-session": a detector calibrated on an earlier day);
- (b) session 1 plus the session-2 offline phase ("cumulative": recalibration with new data).

Both are compared with the O4.05 within-session result by McNemar's exact test. Session-1 files are streamed one at a
time from Google Drive because the local disk cannot hold the 21 GB.

## C1 (2026-10-20, O4.10): number-audit tokenizer read digits inside patient IDs
**Check:** O4.10 "every number in every report is traced".
**Problem:** the first run FAILED because the tokenizer `(?<![A-Za-z])\d+...` matched the "6" in "P06" (the
preceding character is the digit 0, not a letter). The reports themselves were correct.
**Correction:** the tokenizer now requires that no letter, digit or decimal point precedes a number. A unit test was
added. The first-run state is kept in `state/history/O4_10_first_run_FAIL.json`. No report text, input or rule
changed.

## K10 (2026-10-20, O4.10): report sets, PDF form and display precision
- Report sets: A baseline (38 patients), B follow-up with no true change (previous = first half-night, current =
  second half-night), and C follow-up with a simulated true change of +2 × MDC95. The cohort percentile of a follow-up
  value is its mid-rank position among the 38 whole-night values.
- PDF: one PDF per set, one page per patient (pandoc + tectonic). Markdown and a JSON sidecar (inputs, every printed
  number, fired rules) are kept per patient.
- Probabilities are printed with 3 decimals. With 2 decimals, an upper range of 0.4953 showed as "0.50" while rule
  R1 (range contains 0.5) correctly did not fire, which looked contradictory. Display only; no rule changed.

## C2 (2026-10-20, verification after O4.12): number audit depended on the repository's location
**Check:** O4.12 "every number traced" (scripts/audit_numbers.py) and the reference builder.
**Problem:** a full re-run in a fresh clone from GitHub reproduced every result exactly, but O4.12 failed there. The
audit found the Objective-2/3 source files by looking next to the repository folder. In the clone, those files were
absent and were silently skipped, so one reference page number could not be traced.
**Correction:** both scripts now take the upstream folders from the frozen protocol (`inputs.objective2/3.root`), and
the audit stops with an error if any source file is missing, instead of skipping it. No document, number or result
changed. The original location passed because the files were present there.

## D2 (2026-10-26): addendum A-EXT for the Bath cohort (step O4.13), frozen before any data access
**What:** `config/addendum_A_EXT.yaml` defines how the Bath MI-BCI DoC cohort (doi:10.15125/BATH-01632) is used if access
is granted: (1) M2 command-following on patient EEG with the frozen pipeline unchanged, time-ordered train/test split,
at least 20 kept trials per class, LIS patients as the primary (positive-control) endpoint, MCS/UWS detection descriptive,
shuffled-label safety check; (2) M1 between-session ICC, SEM and MDC95 from O2.15 per-session values; (3) M3 reports with
a real previous session. Metadata choices are committed before any EEG analysis; results are hashed before the group join.
**Why:** the frozen protocol says "if it arrives, a frozen addendum defines its use" (`inputs.external_bath`). The
endpoints, the LIS positive control and the M1 between-session analysis are new, so they are logged here.
**Effect:** none on any existing result. Prespecified with respect to the Bath data, but written after all internal O4
results were known. Approved by the user ("approve O4 A-EXT", 2026-10-26); SHA-256 in `config/addendum_A_EXT.sha256`;
tag `O4-addendum-A-EXT-frozen`.

## D3 (2026-11-09): patient P42 excluded as a duplicate of P40; upstream files replaced by the re-run versions
**What:** `Patient_40_VS.edf` and `Patient_42_VS.edf` are byte-identical (thesis-level ID T-DUP). P42 is removed in one
place (`common.DUPLICATE_EXCLUDED_D3`, `common.doc_edfs()`), and the O2/O3 inputs no longer contain it. New sets: all DoC
recordings 41 (12 MCS, 29 VS/UWS); primary 37 (11 MCS, 26 VS/UWS). The upstream hashes in the frozen protocol are replaced
by those of the re-run Objectives 1-3 in `config/d3_upstream_inputs.yaml` (tags O1-dedup37, O2-dedup37.1, O3-dedup37).
Step checks that hard-coded 38/27/42 or 114 reports now read the counts from `common.py`. The protocol, addendum A-EXT,
modules, rules, thresholds, seeds and permutation counts are unchanged, and each patient keeps the same random seed.
**Why:** one VS/UWS recording was counted twice. O4 uses the cohort for percentiles, reliability, MDC95 and the false-alarm
rate, and takes the O3 probabilities from a handover that has been refitted without P42.
**Re-run:** O4.01-O4.04, O4.06, O4.07, O4.09-O4.12. **Not re-run:** O4.05 and O4.08 (healthy OpenBMI only; no patient data).
**Effect:** every patient-set-dependent number changes and is reported as OLD (n = 38) vs NEW (n = 37) in
`docs/review/O4_DEDUP37.md`. Found after all O4 results were known; it is a data-correctness fix, not an analysis choice.
Requested by the user ("Re-run O1-O4 without P42 as a logged deviation in each repo", 2026-10-27; "Yes, re-run
Objective 4", 2026-11-09). PI review pending.

## D4 (2026-12-02): addendum A-BLOCK, blocked pseudo-command design (post hoc, step O4.B1)
**What:** a new exploratory analysis in the task-free DoC EEG: pseudo-commands given in blocks (b = 5, 10, 50) instead of
random order, tested with the prespecified trial-wise permutation and with a block-wise permutation. Plan frozen in
`config/addendum_A_BLOCK.yaml` (SHA-256 in `config/addendum_A_BLOCK.sha256`, tag `O4-addendum-A-BLOCK-frozen`) before it
was run. **Why:** reviewer-level question for the M2 conference paper: does a common bedside design create false alarms?
**Effect:** none on any existing result; all outputs are new files labelled post hoc. Requested by the user
("perform above", 2026-12-02). PI review pending.

## D5 (2026-12-06): addendum A-ROBUST, repeated pseudo-label assignments and exact block-wise test (post hoc, step O4.B2)
**What:** (a) the task-free DoC false-alarm analysis repeated with 20 independent random label assignments per recording
(same onsets, detector and test); (b) the O4.B1 block-wise test recomputed by exact enumeration of all block assignments.
Plan frozen in `config/addendum_A_ROBUST.yaml` (SHA-256 in `config/addendum_A_ROBUST.sha256`, tag
`O4-addendum-A-ROBUST-frozen`) before it was run. **Why:** internal review 1 of the ESCI 2027 M2 paper (points 5c, 5d).
**Effect:** none on any existing result; new output files labelled post hoc. Requested by the user ("perform all fix",
2026-12-06). PI review pending.
