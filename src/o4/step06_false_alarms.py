"""O4.06: Module 2 primary safety endpoint, the false-alarm rate of the command-following test.

1. DoC null: overnight EEG of every DoC recording (no task). 200 pseudo-trials of 4 s are drawn at random (seeded)
   from 30-s windows that Objective 2 marked clean in BOTH C3 and C4; sorted in time, the first 100 form the
   "training phase" and the last 100 the "test phase"; each phase gets random balanced left/right pseudo-commands.
   The identical pipeline and rule (CSP + shrinkage LDA, C3/C4, permutation p < 0.05) is applied. Any "detected"
   is a false alarm. Target <= 5 %; stop rule > 10 %.
2. Healthy null: OpenBMI session 2, real training labels, test labels shuffled once (seeded).
Channels: the unlabelled (device common reference) C3 and C4 present in all 41 unique EDFs (clarification K8; D3).

Run:  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m src.o4.step06_false_alarms
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.o4 import common, mi
from src.o4.common import Gate
from src.o4.edf import read_edf, to_volts
from src.o4.step01_verify_inputs import edf_patient_id
from src.o4.step04_monitoring import wilson
from src.o4.step05_cf_healthy import CACHE, evaluable, load_cached, participant_seed

P = common.PROTOCOL
PRIMARY = P["module2_command_following"]["montages"]["primary"]
N_TRIALS, SEG_S = 200, 4.0
WIN_S = 30.0
DOC_FS_WINDOWS = 128  # O2 window table: start/stop in samples at the 128-Hz DoC EEG rate


def clean_windows(win: pd.DataFrame, patient: str, channels: list[str]) -> pd.DataFrame:
    """30-s units that are clean (listed, not clip-excluded) in every requested monopolar derivation."""
    w = win[(win.patient == patient) & (~win.clip_excluded)]
    sets = [set(w.loc[w.derivation == c, "unit"]) for c in channels]
    units = sorted(set.intersection(*sets)) if sets else []
    return w[(w.derivation == channels[0]) & (w.unit.isin(units))].sort_values("start")


def pseudo_trials(starts_s: np.ndarray, rng: np.random.Generator, n: int = N_TRIALS) -> tuple[np.ndarray, np.ndarray]:
    """Draw n non-overlapping 4-s segments from 30-s windows; return time-sorted onsets (s) and labels.

    Each half (first n/2 = training phase, last n/2 = test phase) gets balanced, randomly ordered left/right labels.
    """
    per_win = int(WIN_S // SEG_S)
    cand = (starts_s[:, None] + SEG_S * np.arange(per_win)[None, :]).ravel()
    onsets = np.sort(rng.choice(cand, size=n, replace=False))
    half = n // 2
    labels = np.concatenate([rng.permutation(np.array(["left", "right"] * (half // 2))) for _ in range(2)])
    return onsets, labels


def doc_null(edf_path, win: pd.DataFrame, montage: list[str], seed: int, n_perm: int, detector="csp_lda",
             threshold: float = mi.REJECT_UV, n_trials: int = N_TRIALS, phase_part: str | None = None,
             epoch=mi.EPOCH) -> dict:  # fmt: skip
    pid = edf_patient_id(edf_path.name)
    row = dict(patient=pid)
    w = clean_windows(win, pid, montage)
    if phase_part is not None:
        w = w[w.half == phase_part]
    if len(w) * int(WIN_S // SEG_S) < n_trials:
        return row | dict(evaluable=False, reason=f"only {len(w)} clean windows")
    e = read_edf(edf_path, labels=montage)
    sig = {s.label: s for s in e.signals if s.label in montage}
    fs = {sig[c].sfreq for c in montage}
    if fs != {DOC_FS_WINDOWS}:
        return row | dict(evaluable=False, reason=f"EEG rate {fs}")
    x = np.column_stack([sig[c].data * to_volts(sig[c]) * 1e6 for c in montage])  # microvolt
    duration_s = len(x) / DOC_FS_WINDOWS
    rng = np.random.default_rng(seed)
    onsets, labels = pseudo_trials(w.start.to_numpy() / DOC_FS_WINDOWS, rng, n_trials)
    if onsets.max() + SEG_S > duration_s:
        return row | dict(evaluable=False, reason="window outside the recording")
    xp = mi.preprocess_continuous(x, DOC_FS_WINDOWS)
    ep = mi.epochs(xp, onsets, epoch)
    keep = mi.keep_mask(ep, threshold)
    half = n_trials // 2
    tr, te = np.arange(n_trials) < half, np.arange(n_trials) >= half
    Xtr, ytr, Xte, yte = ep[tr & keep], labels[tr & keep], ep[te & keep], labels[te & keep]
    row |= dict(n_clean_windows=len(w), n_train=len(ytr), n_test=len(yte), rejected=int((~keep).sum()))
    if not (evaluable(ytr) and evaluable(yte)):
        return row | dict(evaluable=False, reason="too few trials after rejection")
    return row | dict(evaluable=True) | mi.evaluate(Xtr, ytr, Xte, yte, detector, n_perm, rng)


def healthy_shuffled(path, montage: list[str], seed: int, n_perm: int) -> dict:
    d = load_cached(path, montage)
    (Xtr, ytr, _), (Xte, yte, _) = d["train"], d["test"]
    row = dict(participant=path.stem)
    if not (evaluable(ytr) and evaluable(yte)):
        return row | dict(evaluable=False)
    rng = np.random.default_rng(seed)
    return row | dict(evaluable=True) | mi.evaluate(Xtr, ytr, Xte, rng.permutation(yte), "csp_lda", n_perm, rng)


def rate(df: pd.DataFrame) -> dict:
    ev = df[df.evaluable]
    k = int((ev.p < 0.05).sum())
    lo, hi = wilson(k, len(ev))
    return dict(n=len(df), n_evaluable=len(ev), n_false_alarms=k, rate=round(k / len(ev), 4) if len(ev) else None,
                wilson95=[round(lo, 4), round(hi, 4)], mean_auc=round(float(ev.auc.mean()), 4),
                false_alarm_ids=ev.loc[ev.p < 0.05].iloc[:, 0].tolist())  # fmt: skip


def main() -> str:
    g = Gate("O4.06", "Module 2: false-alarm rate (primary safety endpoint)", requires="O4.05")
    s = P["settings"]
    win_path = common.upstream("objective2") / "outputs/o2_03_doc_windows.parquet"
    win = pd.read_parquet(win_path)
    edfs = common.doc_edfs()
    rows = Parallel(n_jobs=6)(
        delayed(doc_null)(f, win, PRIMARY, s["seed"] + 500_000 + int(edf_patient_id(f.name)[1:]), s["permutations"]) for f in edfs
    )
    doc = pd.DataFrame(rows).sort_values("patient")
    primary_ids = set(pd.read_csv(common.OUT / "o4_02_patient_index.csv").patient)
    doc["in_primary_set"] = doc.patient.isin(primary_ids)
    doc.to_csv(common.OUT / "o4_06_doc_null.csv", index=False)

    files = sorted(CACHE.glob("s*.npz"))
    hrows = Parallel(n_jobs=8)(
        delayed(healthy_shuffled)(f, PRIMARY, participant_seed(s["seed"], f.stem) + 7, s["permutations"]) for f in files
    )
    healthy = pd.DataFrame(hrows)
    healthy.to_csv(common.OUT / "o4_06_healthy_shuffled.csv", index=False)

    r_doc, r_doc_primary, r_h = rate(doc), rate(doc[doc.in_primary_set]), rate(healthy)
    g.check(f"{common.N_DOC} DoC recordings processed", len(doc) == common.N_DOC, len(doc))
    g.check(
        f"at least {common.N_PRIMARY} DoC recordings evaluable",
        r_doc["n_evaluable"] >= common.N_PRIMARY,
        r_doc["n_evaluable"],
        "review",
    )
    g.check("STOP RULE: DoC false-alarm rate <= 10 %", r_doc["rate"] is not None and r_doc["rate"] <= 0.10, r_doc["rate"])
    g.check("DoC false-alarm rate <= 5 % target", r_doc["rate"] is not None and r_doc["rate"] <= 0.05, r_doc["rate"], "review")
    g.check(
        "healthy shuffled-label false-alarm rate <= 10 %", r_h["rate"] is not None and r_h["rate"] <= 0.10, r_h["rate"], "review"
    )
    g.results |= dict(doc_all=r_doc, doc_primary=r_doc_primary, healthy_shuffled=r_h,
                      doc_windows_file_sha256=common.sha256(win_path),
                      not_evaluable=doc.loc[~doc.evaluable, ["patient", "reason"]].to_dict(orient="records"))  # fmt: skip
    return g.finish()


if __name__ == "__main__":
    main()
