"""O4.B1 (POST HOC, addendum A-BLOCK, deviation D4): blocked pseudo-commands in task-free DoC EEG.

Same recordings, onsets, processing and detector as O4.06; only the label order and the permutation scheme change.
Label designs: random (O4.06, sanity check), blocks of b = 5, 10, 50 alternating left/right. Tests: trial-wise
permutation (prespecified O4 rule) and block-wise permutation (whole blocks keep their label; b = 5 and 10 only).

Run:  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m src.o4.stepB1_block_design
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata

from src.o4 import common, mi
from src.o4.edf import read_edf, to_volts
from src.o4.step01_verify_inputs import edf_patient_id
from src.o4.step04_monitoring import wilson
from src.o4.step05_cf_healthy import evaluable
from src.o4.step06_false_alarms import DOC_FS_WINDOWS, N_TRIALS, PRIMARY, SEG_S, WIN_S, clean_windows, doc_null, pseudo_trials

BLOCK_SIZES = (5, 10, 50)
BLOCKWISE = (5, 10)


def block_labels(n: int, b: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Labels for n consecutive trials in alternating blocks of b (random starting class) and the block index."""
    if n % (2 * b):
        raise ValueError("n must be a multiple of 2*b")
    first = rng.integers(2)
    names = np.array(["left", "right"])
    block = np.arange(n) // b
    return names[(block + first) % 2], block


def block_permutation_test(score: np.ndarray, y_pos: np.ndarray, block: np.ndarray, n_perm: int,
                           rng: np.random.Generator) -> tuple[float, float]:  # fmt: skip
    """One-sided AUC test permuting the labels of whole blocks (each block has one label)."""
    ranks = rankdata(score)
    pos = np.asarray(y_pos, dtype=bool)
    ids, inv = np.unique(block, return_inverse=True)
    blab = np.array([pos[inv == i][0] for i in range(len(ids))])
    if any(len(set(pos[inv == i])) > 1 for i in range(len(ids))):
        raise ValueError("a block contains both labels")
    obs = mi.auc_from_ranks(ranks, pos)
    null = np.array([mi.auc_from_ranks(ranks, rng.permutation(blab)[inv]) for _ in range(n_perm)])
    return float(obs), float((1 + (null >= obs - 1e-12).sum()) / (n_perm + 1))


def blocked_null(edf_path, win: pd.DataFrame, seed: int, n_perm: int, montage=PRIMARY) -> list[dict]:
    pid = edf_patient_id(edf_path.name)
    base = dict(patient=pid)
    w = clean_windows(win, pid, montage)
    if len(w) * int(WIN_S // SEG_S) < N_TRIALS:
        return [base | dict(design=f"block{b}", evaluable=False, reason=f"only {len(w)} clean windows") for b in BLOCK_SIZES]
    e = read_edf(edf_path, labels=montage)
    sig = {s.label: s for s in e.signals if s.label in montage}
    if {sig[c].sfreq for c in montage} != {DOC_FS_WINDOWS}:
        return [base | dict(design=f"block{b}", evaluable=False, reason="EEG rate") for b in BLOCK_SIZES]
    x = np.column_stack([sig[c].data * to_volts(sig[c]) * 1e6 for c in montage])
    rng = np.random.default_rng(seed)  # same seed as O4.06 -> identical onsets
    onsets, _ = pseudo_trials(w.start.to_numpy() / DOC_FS_WINDOWS, rng, N_TRIALS)
    if onsets.max() + SEG_S > len(x) / DOC_FS_WINDOWS:
        return [base | dict(design=f"block{b}", evaluable=False, reason="window outside") for b in BLOCK_SIZES]
    ep = mi.epochs(mi.preprocess_continuous(x, DOC_FS_WINDOWS), onsets)
    keep = mi.keep_mask(ep)
    half = N_TRIALS // 2
    tr, te = np.arange(N_TRIALS) < half, np.arange(N_TRIALS) >= half
    rows = []
    for b in BLOCK_SIZES:
        lrng = np.random.default_rng(seed + 1 + b)
        (ltr, btr), (lte, bte) = block_labels(half, b, lrng), block_labels(half, b, lrng)
        labels, blocks = np.concatenate([ltr, lte]), np.concatenate([btr, bte + 1000])
        Xtr, ytr = ep[tr & keep], labels[tr & keep]
        Xte, yte, bk = ep[te & keep], labels[te & keep], blocks[te & keep]
        row = base | dict(design=f"block{b}", n_train=len(ytr), n_test=len(yte), rejected=int((~keep).sum()))
        if not (evaluable(ytr) and evaluable(yte)):
            rows.append(row | dict(evaluable=False, reason="too few trials"))
            continue
        model = mi.make_detector("csp_lda").fit(Xtr, ytr)
        sgn = 1 if list(model.classes_).index("right") == 1 else -1
        s = mi.scores(model, Xte) * sgn
        prng = np.random.default_rng(seed + 7 + b)
        auc, p_trial = mi.permutation_test(s, yte == "right", n_perm, prng)
        p_block = block_permutation_test(s, yte == "right", bk, n_perm, prng)[1] if b in BLOCKWISE else np.nan
        rows.append(row | dict(evaluable=True, auc=auc, p_trialwise=p_trial, p_blockwise=p_block,
                               accuracy=float(np.mean(model.predict(Xte) == yte))))  # fmt: skip
    return rows


def summarise(df: pd.DataFrame, pcol: str) -> dict:
    ev = df[df.evaluable == True]  # noqa: E712
    ev = ev[ev[pcol].notna()]
    k = int((ev[pcol] < 0.05).sum())
    lo, hi = wilson(k, len(ev))
    return dict(n_evaluable=len(ev), n_false_alarms=k, rate=round(k / len(ev), 4) if len(ev) else None,
                wilson95=[round(lo, 4), round(hi, 4)], mean_auc=round(float(ev.auc.mean()), 4) if len(ev) else None)  # fmt: skip


def main() -> dict:
    s = common.PROTOCOL["settings"]
    win = pd.read_parquet(common.upstream("objective2") / "outputs/o2_03_doc_windows.parquet")
    edfs = common.doc_edfs()
    seeds = {f: s["seed"] + 500_000 + int(edf_patient_id(f.name)[1:]) for f in edfs}  # identical to O4.06
    # sanity check: the random design must reproduce O4.06 exactly
    rnd = pd.DataFrame(Parallel(n_jobs=6)(delayed(doc_null)(f, win, PRIMARY, seeds[f], s["permutations"]) for f in edfs))
    ref = pd.read_csv(common.OUT / "o4_06_doc_null.csv")
    m = rnd.merge(ref, on="patient", suffixes=("", "_ref"))
    ev = m[m.evaluable == True]  # noqa: E712
    reproduced = bool(len(m) == len(ref) and np.allclose(ev.p, ev.p_ref) and np.allclose(ev.auc, ev.auc_ref))
    rows = Parallel(n_jobs=6)(delayed(blocked_null)(f, win, seeds[f], s["permutations"]) for f in edfs)
    df = pd.DataFrame([r for rr in rows for r in rr]).sort_values(["design", "patient"])
    df.to_csv(common.OUT / "o4_B1_block_design.csv", index=False)
    summary = dict(random_reproduces_O4_06=reproduced, random_trialwise=summarise(rnd, "p"))
    for b in BLOCK_SIZES:
        d = df[df.design == f"block{b}"]
        summary[f"block{b}_trialwise"] = summarise(d, "p_trialwise")
        if b in BLOCKWISE:
            summary[f"block{b}_blockwise"] = summarise(d, "p_blockwise")
    (common.OUT / "o4_B1_summary.json").write_text(json.dumps(summary, indent=2))
    (common.ROOT / "state" / "O4_B1.json").write_text(json.dumps(dict(step="O4.B1", post_hoc=True,
                                                                        addendum="config/addendum_A_BLOCK.yaml",
                                                                        summary=summary), indent=2))  # fmt: skip
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
