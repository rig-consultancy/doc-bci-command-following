"""O4.07: Module 2 replication on BCI Competition IV-2a and montage comparison.

1. Replication: BCI IV-2a (BNCI .mat copy restored from Google Drive), 9 participants, left vs right hand only;
   detector fitted on session T, tested on session E; same preprocessing, detector and permutation rule as O4.05.
   Primary montage C3/C4; all 22 EEG channels as a descriptive reference. Cue = trial start + 2 s (dataset design).
2. Montage comparison on OpenBMI session 2: primary (C3, C4), secondary (F3, F4, C3, C4, O1, O2; the montage common to
   all DoC recordings) and reference (20 sensorimotor channels, from O4.05). Paired comparison by McNemar's exact test.
3. Safety of the secondary montage: DoC false-alarm rate with the 6-channel montage (same procedure as O4.06).

Run:  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m src.o4.step07_replication_montages
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.io as sio
from joblib import Parallel, delayed
from scipy.stats import binomtest

from src.o4 import common, mi
from src.o4.common import Gate
from src.o4.step01_verify_inputs import edf_patient_id
from src.o4.step05_cf_healthy import CACHE, evaluable, participant_seed, run_participant, summarise
from src.o4.step06_false_alarms import doc_null, rate

P = common.PROTOCOL
M = P["module2_command_following"]["montages"]
BCI_DIR = common.ROOT / "data" / "raw" / "bciiv2a_bnci"
BCI_CHANNELS = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
                "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz"]  # fmt: skip
CUE_S = 2.0
LABELS = {1: "left", 2: "right"}


def bci_session(path, channels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Left/right-hand epochs (label-blind preprocessing per run) of one BCI IV-2a session file."""
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    idx = [BCI_CHANNELS.index(c) for c in channels]
    X, y = [], []
    for run in np.atleast_1d(m["data"]):
        if np.size(run.trial) == 0:
            continue
        x = mi.preprocess_continuous(np.asarray(run.X[:, idx], dtype=float), int(run.fs))
        lab = np.asarray(run.y).astype(int)
        onsets = np.asarray(run.trial, dtype=float) / float(run.fs) + CUE_S
        sel = np.isin(lab, list(LABELS))
        X.append(mi.epochs(x, onsets[sel]))
        y.append(np.array([LABELS[v] for v in lab[sel]]))
    return np.concatenate(X), np.concatenate(y)


def bci_participant(k: int, channels: list[str], detector: str, n_perm: int, seed: int) -> dict:
    Xtr, ytr = bci_session(BCI_DIR / f"A0{k}T.mat", channels)
    Xte, yte = bci_session(BCI_DIR / f"A0{k}E.mat", channels)
    ktr, kte = mi.keep_mask(Xtr), mi.keep_mask(Xte)
    row = dict(participant=f"A0{k}", n_train=int(ktr.sum()), n_test=int(kte.sum()),
               rejected_train=int((~ktr).sum()), rejected_test=int((~kte).sum()))  # fmt: skip
    if not (evaluable(ytr[ktr]) and evaluable(yte[kte])):
        return row | dict(evaluable=False)
    rng = np.random.default_rng(seed)
    return row | dict(evaluable=True) | mi.evaluate(Xtr[ktr], ytr[ktr], Xte[kte], yte[kte], detector, n_perm, rng)


def mcnemar(a: pd.Series, b: pd.Series) -> dict:
    """Exact McNemar test on paired detected/not-detected outcomes."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = binomtest(only_a, n, 0.5).pvalue if n else 1.0
    return dict(only_first=only_a, only_second=only_b, p_exact=round(float(p), 4))


def main() -> str:
    g = Gate("O4.07", "Module 2: BCI IV-2a replication and montage comparison", requires="O4.06")
    s = P["settings"]
    files = sorted(BCI_DIR.glob("A0*.mat"))
    g.check("18 BCI IV-2a session files restored from Drive", len(files) == 18, len(files))
    g.results["bciiv2a_sha256"] = {f.name: common.sha256(f) for f in files}

    bci = {}
    for name, chans in (("primary_C3C4", M["primary"]), ("reference_22ch", BCI_CHANNELS)):
        rows = Parallel(n_jobs=9)(
            delayed(bci_participant)(k, chans, "csp_lda", s["permutations"], s["seed"] + 900_000 + k) for k in range(1, 10)
        )
        df = pd.DataFrame(rows).assign(montage=name)
        df.to_csv(common.OUT / f"o4_07_bciiv2a_{name}.csv", index=False)
        bci[name] = summarise(df)
    g.check("all 9 BCI IV-2a participants evaluable (primary)", bci["primary_C3C4"]["n_evaluable"] == 9, bci["primary_C3C4"])
    g.check("leakage alarm: BCI IV-2a primary mean accuracy <= 0.90", bci["primary_C3C4"]["mean_accuracy"] <= 0.90,
            bci["primary_C3C4"]["mean_accuracy"])  # fmt: skip

    cached = sorted(CACHE.glob("s*.npz"))
    rows = Parallel(n_jobs=8)(
        delayed(run_participant)(f, M["secondary"], "csp_lda", s["permutations"], participant_seed(s["seed"], f.stem))
        for f in cached
    )
    sec = pd.DataFrame(rows).assign(montage="secondary_6ch", detected=lambda d: d.p < 0.05)
    sec.to_csv(common.OUT / "o4_07_cf_healthy_secondary_6ch.csv", index=False)
    prim = pd.read_csv(common.OUT / "o4_05_cf_healthy_primary_C3C4.csv")
    ref = pd.read_csv(common.OUT / "o4_05_cf_healthy_reference_20ch.csv")
    det = pd.DataFrame({"primary": prim.p < 0.05, "secondary": sec.p < 0.05, "reference": ref.p < 0.05})
    montage_cmp = dict(
        secondary_6ch=summarise(sec),
        primary_vs_secondary=mcnemar(det.primary, det.secondary),
        primary_vs_reference=mcnemar(det.primary, det.reference),
        secondary_vs_reference=mcnemar(det.secondary, det.reference),
    )
    g.check("OpenBMI secondary montage: all 54 evaluable", montage_cmp["secondary_6ch"]["n_evaluable"] == 54, "", "review")

    win = pd.read_parquet(common.upstream("objective2") / "outputs/o2_03_doc_windows.parquet")
    edfs = common.doc_edfs()
    drows = Parallel(n_jobs=6)(
        delayed(doc_null)(f, win, M["secondary"], s["seed"] + 600_000 + int(edf_patient_id(f.name)[1:]), s["permutations"])
        for f in edfs
    )
    doc6 = pd.DataFrame(drows).sort_values("patient")
    doc6.to_csv(common.OUT / "o4_07_doc_null_secondary_6ch.csv", index=False)
    fa6 = rate(doc6)
    g.check(
        "secondary montage DoC false-alarm rate <= 10 %", fa6["rate"] is not None and fa6["rate"] <= 0.10, fa6["rate"], "review"
    )

    g.results |= dict(bciiv2a=bci, openbmi_montages=montage_cmp, doc_false_alarms_secondary_6ch=fa6,
                      doc6_not_evaluable=doc6.loc[~doc6.evaluable, ["patient", "reason"]].to_dict(orient="records"))  # fmt: skip
    return g.finish()


if __name__ == "__main__":
    main()
