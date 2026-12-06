"""O4.B2 (POST HOC, addendum A-ROBUST, deviation D5): robustness of the task-free DoC false-alarm rate.

(a) 20 independent random pseudo-label assignments per recording (same onsets, detector and trial-wise test as O4.06).
(b) Exact block-wise permutation test for the O4.B1 blocked designs (b = 5, 10) by full enumeration of block assignments.

Run:  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m src.o4.stepB2_robust_null
"""

from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata

from src.o4 import common, mi
from src.o4.edf import read_edf, to_volts
from src.o4.step01_verify_inputs import edf_patient_id
from src.o4.step04_monitoring import wilson
from src.o4.step05_cf_healthy import evaluable
from src.o4.step06_false_alarms import DOC_FS_WINDOWS, N_TRIALS, PRIMARY, SEG_S, WIN_S, clean_windows, pseudo_trials
from src.o4.stepB1_block_design import BLOCKWISE, block_labels

K_LABEL_SETS = 20
LABEL_SEED_OFFSET = 3_000_000


def exact_block_p(score: np.ndarray, y_pos: np.ndarray, block: np.ndarray) -> tuple[float, float, int]:
    """Exact one-sided block-wise permutation p of AUC > 0.5: all assignments of the observed number of positive blocks.

    Returns (observed AUC, exact p, number of assignments). The observed assignment is one of them, so p >= 1/n.
    """
    ranks = rankdata(score)
    pos = np.asarray(y_pos, dtype=bool)
    ids, inv = np.unique(block, return_inverse=True)
    if any(len(set(pos[inv == i])) > 1 for i in range(len(ids))):
        raise ValueError("a block contains both labels")
    m = np.bincount(inv).astype(float)  # trials per block
    r = np.bincount(inv, weights=ranks)  # rank sum per block
    blab = np.array([pos[inv == i][0] for i in range(len(ids))])
    n, k = len(ids), int(blab.sum())
    a = np.array([np.isin(np.arange(n), c) for c in combinations(range(n), k)])
    n1 = a @ m
    n0 = m.sum() - n1
    auc = (a @ r - n1 * (n1 + 1) / 2) / (n1 * n0)
    obs = mi.auc_from_ranks(ranks, pos)
    return float(obs), float((auc >= obs - 1e-12).sum() / len(auc)), len(auc)


def load(edf_path, win: pd.DataFrame, seed: int):
    """Epochs (O4.06 onsets) and keep-mask of one recording, or a reason string if not evaluable."""
    pid = edf_patient_id(edf_path.name)
    w = clean_windows(win, pid, PRIMARY)
    if len(w) * int(WIN_S // SEG_S) < N_TRIALS:
        return f"only {len(w)} clean windows"
    e = read_edf(edf_path, labels=PRIMARY)
    sig = {s.label: s for s in e.signals if s.label in PRIMARY}
    if {sig[c].sfreq for c in PRIMARY} != {DOC_FS_WINDOWS}:
        return "EEG rate"
    x = np.column_stack([sig[c].data * to_volts(sig[c]) * 1e6 for c in PRIMARY])
    onsets, labels06 = pseudo_trials(w.start.to_numpy() / DOC_FS_WINDOWS, np.random.default_rng(seed), N_TRIALS)
    if onsets.max() + SEG_S > len(x) / DOC_FS_WINDOWS:
        return "window outside"
    ep = mi.epochs(mi.preprocess_continuous(x, DOC_FS_WINDOWS), onsets)
    return ep, mi.keep_mask(ep)


def fit_score(ep, keep, labels, tr, te):
    Xtr, ytr, Xte, yte = ep[tr & keep], labels[tr & keep], ep[te & keep], labels[te & keep]
    if not (evaluable(ytr) and evaluable(yte)):
        return None
    model = mi.make_detector("csp_lda").fit(Xtr, ytr)
    sgn = 1 if list(model.classes_).index("right") == 1 else -1
    return mi.scores(model, Xte) * sgn, yte


def one_recording(edf_path, win: pd.DataFrame, seed: int, n_perm: int) -> tuple[list[dict], list[dict]]:
    pid = edf_patient_id(edf_path.name)
    got = load(edf_path, win, seed)
    if isinstance(got, str):
        return [dict(patient=pid, evaluable=False, reason=got)], [dict(patient=pid, evaluable=False, reason=got)]
    ep, keep = got
    half = N_TRIALS // 2
    tr, te = np.arange(N_TRIALS) < half, np.arange(N_TRIALS) >= half
    rep = []
    for k in range(1, K_LABEL_SETS + 1):
        lrng = np.random.default_rng(seed + LABEL_SEED_OFFSET + 1000 * k)
        labels = np.concatenate([lrng.permutation(np.array(["left", "right"] * (half // 2))) for _ in range(2)])
        fs = fit_score(ep, keep, labels, tr, te)
        if fs is None:
            rep.append(dict(patient=pid, label_set=k, evaluable=False, reason="too few trials"))
            continue
        s, yte = fs
        auc, p = mi.permutation_test(s, yte == "right", n_perm, np.random.default_rng(seed + LABEL_SEED_OFFSET + 1000 * k + 7))
        rep.append(dict(patient=pid, label_set=k, evaluable=True, auc=auc, p=p))
    blk = []
    for b in BLOCKWISE:  # identical labels to O4.B1
        lrng = np.random.default_rng(seed + 1 + b)
        (ltr, btr), (lte, bte) = block_labels(half, b, lrng), block_labels(half, b, lrng)
        labels, blocks = np.concatenate([ltr, lte]), np.concatenate([btr, bte + 1000])
        fs = fit_score(ep, keep, labels, tr, te)
        if fs is None:
            blk.append(dict(patient=pid, design=f"block{b}", evaluable=False, reason="too few trials"))
            continue
        s, yte = fs
        auc, p, n_assign = exact_block_p(s, yte == "right", blocks[te & keep])
        blk.append(dict(patient=pid, design=f"block{b}", evaluable=True, auc=auc, p_exact=p, n_assignments=n_assign))
    return rep, blk


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return dict(k=k, n=n, rate=round(k / n, 4), wilson95=[round(lo, 4), round(hi, 4)])


def main() -> dict:
    s = common.PROTOCOL["settings"]
    win = pd.read_parquet(common.upstream("objective2") / "outputs/o2_03_doc_windows.parquet")
    edfs = common.doc_edfs()
    seeds = {f: s["seed"] + 500_000 + int(edf_patient_id(f.name)[1:]) for f in edfs}  # identical to O4.06
    res = Parallel(n_jobs=6)(delayed(one_recording)(f, win, seeds[f], s["permutations"]) for f in edfs)
    rep = pd.DataFrame([r for rr, _ in res for r in rr])
    blk = pd.DataFrame([r for _, bb in res for r in bb])
    rep.to_csv(common.OUT / "o4_B2_repeated_labels.csv", index=False)
    blk.to_csv(common.OUT / "o4_B2_exact_blockwise.csv", index=False)

    ev = rep[rep.evaluable == True].copy()  # noqa: E712
    ev["fa"] = ev.p < 0.05
    per_set = ev.groupby("label_set").agg(n=("fa", "size"), k=("fa", "sum"))
    per_set["rate"] = per_set.k / per_set.n
    per_rec = ev.groupby("patient").fa.mean()
    summary = dict(
        n_recordings=int(ev.patient.nunique()),
        label_sets=K_LABEL_SETS,
        false_alarms_per_set=per_set.k.astype(int).tolist(),
        rate_mean=round(float(per_set.rate.mean()), 4),
        rate_median=round(float(per_set.rate.median()), 4),
        rate_min=round(float(per_set.rate.min()), 4),
        rate_max=round(float(per_set.rate.max()), 4),
        pooled=rate(int(ev.fa.sum()), len(ev)),
        recordings_fa_more_than_5pct_of_sets=int((per_rec > 0.05).sum()),
        max_fa_share_one_recording=round(float(per_rec.max()), 4),
    )
    b1 = pd.read_csv(common.OUT / "o4_B1_block_design.csv")
    for b in BLOCKWISE:
        d = blk[(blk.design == f"block{b}") & (blk.evaluable == True)]  # noqa: E712
        m = d.merge(b1[b1.design == f"block{b}"][["patient", "auc", "p_blockwise"]], on="patient", suffixes=("", "_b1"))
        summary[f"block{b}_exact"] = rate(int((d.p_exact < 0.05).sum()), len(d)) | dict(
            n_assignments=int(d.n_assignments.max()),
            min_possible_p=round(1 / d.n_assignments.max(), 6),
            auc_matches_B1=bool(np.allclose(m.auc, m.auc_b1)),
            same_decisions_as_B1=int(((m.p_exact < 0.05) == (m.p_blockwise < 0.05)).sum()),
        )
    (common.OUT / "o4_B2_summary.json").write_text(json.dumps(summary, indent=2))
    (common.ROOT / "state" / "O4_B2.json").write_text(json.dumps(dict(step="O4.B2", post_hoc=True,
                                                                        addendum="config/addendum_A_ROBUST.yaml",
                                                                        summary=summary), indent=2))  # fmt: skip
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
