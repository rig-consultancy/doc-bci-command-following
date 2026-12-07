# Interpretable BCI-oriented EEG framework for disorders of consciousness (Objective 4) - analysis code

Code for the PhD project "Brain-Computer Interface for Neurorehabilitation" (D. Y. Patil International University, Pune).
It contains the prespecified analysis pipeline of the O4 framework and the scripts of the conference paper on the
motor-imagery command-following test (module M2): false alarms in task-free DoC EEG, sensitivity in healthy MI data,
montage and decision-rule comparisons, predictive values, and the blocked-command analysis (addendum A-BLOCK).

**No data are included.** All datasets are public and must be downloaded from their sources:
- OpenBMI (Lee et al., GigaScience 2019, doi:10.1093/gigascience/giz002)
- BCI Competition IV dataset 2a (Tangermann et al., Front Neurosci 2012, doi:10.3389/fnins.2012.00055)
- DoC polysomnography (Nekrasova et al., Mendeley Data 2020, doi:10.17632/6wx4n25h4v.1)

Layout: `config/` frozen protocol and addenda (SHA-256 files; absolute input paths are those of the authors' machine
and are part of the frozen, hashed protocol), `src/o4/` steps O4.01-O4.12, O4.B1 and O4.B2, `tests/` unit tests,
`scripts/` figures and checks, `REPRODUCIBILITY.md` filter, reference, permutation and seed details, `REPRODUCE.md` how to reproduce every table and figure, `results/` anonymized per-recording results (DoC, OpenBMI), `docs/deviations.md` protocol deviations log, `paper_acct2027/` paper-specific scripts (post hoc analyses, figures, number checks) and the paper's **Supplementary Material** (`paper_acct2027/supplement.pdf`: extended methods, robustness table, predictive values, DoC cohort notes).

Environment: Python 3.12; exact versions in `requirements-lock.txt`. Run a step with
`OMP_NUM_THREADS=1 PYTHONPATH=. python -m src.o4.step06_false_alarms`. Tests: `PYTHONPATH=. pytest -q`.
OpenBMI session 1 location for step O4.08: environment variable `O4_OPENBMI_S1_DIR`.
