# Reproducing the tables and figures of the conference paper

**Setup**
1. Environment: Python 3.12, `pip install -r requirements-lock.txt`. This gives NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1 and the rest of the pinned versions.
2. Data: download the three public datasets listed in README.md and set the input paths in `config/` (or the environment variables named there).
3. Checksums: the frozen protocol and addenda must match their `.sha256` files: `shasum -a 256 -c config/*.sha256`.
4. Deviations from the protocol: see `docs/deviations.md`.

**Running a step:** `OMP_NUM_THREADS=1 PYTHONPATH=. python -m src.o4.<step>`. The `paper_acct2027` scripts are run from that folder with `python <script>.py`.

| Paper item | Produced by | Output |
|---|---|---|
| Table I (datasets) | dataset papers; counts from `step01_verify_inputs`, `step06_false_alarms` | — |
| Table II, Fig. 2 | `step05_cf_healthy`, `step06_false_alarms`, `step07_replication_montages`; figure `paper_acct2027/make_fig2.py` | `outputs/final/o4_05_*`, `o4_06_*`, `o4_07_*` |
| Transfer across days | `step08_cross_session` | `o4_08_*` |
| Table III (decision rules) | `paper_acct2027/posthoc_decision_rules.py` | `tables/decision_rules.csv` |
| Fig. 3, blocked commands | `stepB1_block_design`, `stepB2_robust_null`; CI `paper_acct2027/posthoc_cluster_ci.py`; figure `make_fig4.py` | `o4_B1_*`, `o4_B2_*` |
| Fig. 1 (design) | `paper_acct2027/make_fig1_drawio.py` (needs the draw.io desktop CLI) | `figures/fig1_design.*` |
| Table IV (literature) | cited papers | — |
| Supplement Table S1 (robustness) | `step11_robustness` | `o4_11_*` |
| Supplement S1 boundary, S5 timing | `paper_acct2027/posthoc_boundary.py`, `posthoc_timing.py` (no EEG needed, only the window table) | `tables/train_test_boundary.csv`, `pseudo_trial_timing*.csv` |
| Supplement S3, Fig. S1 (predictive values) | `paper_acct2027/posthoc_ppv.py` | `tables/ppv_*.csv`, `figures/fig3_ppv.*` |
| Supplement S1 filter support (impulse check) | `paper_acct2027/posthoc_filter_support.py` (no data needed) | `tables/filter_support.csv` |
| Supplement S4, Table S3 recomputed from the raw files; signal-copy check | `paper_acct2027/posthoc_reconciliation.py` | `tables/reconciliation.csv` |
| Supplement S4 (cohort) | `paper_acct2027/cohort_check.py` (needs the published table, see REPRODUCIBILITY.md) | — |
| References | `paper_acct2027/build_bib.py` (downloads from doi.org) | `references.bib` |
| **Every number in the paper and supplement** | `paper_acct2027/verify_numbers.py` | prints PASS/FAIL per claim |

The paper scripts write to `paper_acct2027/tables/` and `paper_acct2027/figures/`. Both folders ship with the authors' derived tables, which are also in `results/paper_tables/`. `verify_numbers.py` reads the outputs in `outputs/` and the tables in `paper_acct2027/tables/`. To check the numbers without re-running the pipeline, copy the files in `results/` to `outputs/final/` (step outputs `o4_0*`, `o4_11*`) or to `outputs/` (`o4_B*`).

Running from the public files (copy `results/` into `outputs/` as described above) reproduces the cluster CI, predictive-value and filter-support tables byte-for-byte; this was tested on a fresh download (2026-12-07). `posthoc_decision_rules.py` also needs the BCI IV-2a per-participant results (on request).

Two checks cannot pass from the public files alone:
- The BCI IV-2a checks need the per-participant results, which are not public.
- The published-cohort checks need the transcribed Nekrasova et al. table (see REPRODUCIBILITY.md).

The paper's LaTeX source is not in this repository, so the text checks need the manuscript files from the authors.
