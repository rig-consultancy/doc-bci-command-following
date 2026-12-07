# Per-recording results (DoC and OpenBMI)

Anonymized results from the authors' run, so that the paper's tables can be checked without re-running the pipeline.
- **DoC:** recordings are identified only by the patient number in the public file names (P01–P41).
- **OpenBMI:** participants are identified by their dataset number (s1–s54).
- **BCI IV-2a:** per-participant results are not included. They are available from the corresponding author on request.

| File | Content | Paper |
|---|---|---|
| `o4_06_doc_null.csv` | DoC false-alarm test per recording (C3/C4, random pseudo-commands): AUC, accuracy, p, evaluable / reason | Table II, Fig. 2 |
| `o4_07_doc_null_secondary_6ch.csv` | Same with the 6-channel montage | Table II |
| `o4_B1_block_design.csv` | Blocked pseudo-commands (b = 5, 10, 50): trial-wise and sampled block-wise p | Fig. 3 |
| `o4_B2_exact_blockwise.csv` | Exact block-wise p over all block assignments | Fig. 3, Results D |
| `o4_B2_repeated_labels.csv`, `o4_B2_summary.json` | 20 further random label sets per recording | Results A, Fig. 3 |
| `o4_11_m2_doc_null_variants.csv` | Robustness variants, DoC (summary, with the recordings that gave false alarms) | Supplement Table S1 |
| `o4_05_cf_healthy_primary_C3C4.csv`, `o4_07_cf_healthy_secondary_6ch.csv`, `o4_05_cf_healthy_reference_20ch.csv` | OpenBMI detection per participant, 2 / 6 / 20 channels | Table II, Fig. 2, McNemar tests |
| `o4_06_healthy_shuffled.csv` | OpenBMI with shuffled labels | Table II |
| `o4_08_cross_session.csv`, `o4_08_cumulative.csv` | Transfer across days | Results B |
| `o4_11_m2_healthy_variants.csv` | Robustness variants, OpenBMI (summary) | Supplement Table S1 |
| `paper_tables/*.csv` | Post hoc tables: decision rules, cluster CI, train–test boundary, pseudo-trial timing, filter support, dataset reconciliation, predictive values | Table III; Supplement S1, S3, S5 |
