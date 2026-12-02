"""O4.05: Module 2, motor-imagery command-following in healthy participants (OpenBMI session 2).

For each of the 54 participants: the detector (CSP + shrinkage LDA, primary montage C3/C4) is fitted on the offline
(training) phase and applied to the online (test) phase; the test AUC is permutation-tested (1000 label shuffles,
detector fixed); "command-following detected" if p < 0.05. The 20-channel reference montage is run as a sanity
benchmark against the dataset authors' mean accuracy (71.1 %). Secondary montage/detector: O4.07 and O4.11.

Preprocessed epochs (label-blind) are cached in data/mi_cache/ (git-ignored) for O4.06-O4.08 and O4.11.

Run:  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m src.o4.step05_cf_healthy
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from joblib import Parallel, delayed

from src.o4 import common, mi
from src.o4.common import Gate
from src.o4.step01_verify_inputs import OPENBMI_REFERENCE
from src.o4.step04_monitoring import wilson

P = common.PROTOCOL
M2 = P["module2_command_following"]
PRIMARY = M2["montages"]["primary"]
SECONDARY = M2["montages"]["secondary"]
CACHE_CHANNELS = list(dict.fromkeys(OPENBMI_REFERENCE + SECONDARY))
CACHE = common.ROOT / "data" / "mi_cache" / "openbmi_s2"
MIN_PER_CLASS = 10  # a phase is evaluable only with >= 10 kept trials per class (clarification K7)


def cache_participant(mat: Path, out: Path, epoch=mi.EPOCH) -> str:
    """Load one OpenBMI MI file, preprocess both phases (label-blind) and save epochs of the cache channels."""
    if out.exists():
        return out.name
    m = sio.loadmat(mat, squeeze_me=True, struct_as_record=False)
    arrays = {}
    for phase, key in (("train", "EEG_MI_train"), ("test", "EEG_MI_test")):
        e = m[key]
        chans = [str(c) for c in e.chan]
        idx = [chans.index(c) for c in CACHE_CHANNELS]
        x = mi.preprocess_continuous(np.asarray(e.x[:, idx], dtype=np.float64), int(e.fs))
        onsets_s = np.asarray(e.t, dtype=float) / float(e.fs)
        arrays[f"{phase}_X"] = mi.epochs(x, onsets_s, epoch).astype(np.float32)
        arrays[f"{phase}_y"] = np.asarray(e.y_class).astype(str)
    del m
    gc.collect()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, channels=np.array(CACHE_CHANNELS), **arrays)
    return out.name


def load_cached(path: Path, montage: list[str], threshold: float = mi.REJECT_UV) -> dict:
    d = np.load(path)
    ch = list(d["channels"])
    idx = [ch.index(c) for c in montage]
    out = {}
    for phase in ("train", "test"):
        X = d[f"{phase}_X"][:, idx].astype(np.float64)
        y = d[f"{phase}_y"]
        keep = mi.keep_mask(X, threshold)
        out[phase] = (X[keep], y[keep], int((~keep).sum()))
    return out


def evaluable(y: np.ndarray) -> bool:
    return all((y == c).sum() >= MIN_PER_CLASS for c in ("left", "right"))


def run_participant(path: Path, montage: list[str], detector: str, n_perm: int, seed: int, **kw) -> dict:
    d = load_cached(path, montage, **kw)
    (Xtr, ytr, rtr), (Xte, yte, rte) = d["train"], d["test"]
    row = dict(participant=path.stem, n_train=len(ytr), n_test=len(yte), rejected_train=rtr, rejected_test=rte)
    if not (evaluable(ytr) and evaluable(yte)):
        return row | dict(evaluable=False)
    rng = np.random.default_rng(seed)
    return row | dict(evaluable=True) | mi.evaluate(Xtr, ytr, Xte, yte, detector, n_perm, rng)


def summarise(df: pd.DataFrame, alpha: float = 0.05) -> dict:
    ev = df[df.evaluable]
    k = int((ev.p < alpha).sum())
    lo, hi = wilson(k, len(ev))
    return dict(n=len(df), n_evaluable=len(ev), n_detected=k, sensitivity=round(k / len(ev), 4) if len(ev) else None,
                sensitivity_wilson95=[round(lo, 4), round(hi, 4)], mean_accuracy=round(float(ev.accuracy.mean()), 4),
                median_accuracy=round(float(ev.accuracy.median()), 4), mean_auc=round(float(ev.auc.mean()), 4))  # fmt: skip


def participant_seed(seed: int, name: str) -> int:
    return seed + int(name[1:]) * 1000


def main() -> str:
    g = Gate("O4.05", "Module 2: command-following in healthy participants", requires="O4.04")
    s = P["settings"]
    root = common.upstream("objective1") / P["inputs"]["objective1"]["openbmi_session2"]
    mats = sorted(root.glob("s*/sess02_subj*_EEG_MI.mat"), key=lambda p: int(p.parent.name[1:]))
    g.check("54 OpenBMI session-2 files found", len(mats) == 54, len(mats))
    Parallel(n_jobs=3, verbose=0)(delayed(cache_participant)(f, CACHE / f"s{int(f.parent.name[1:]):02d}.npz") for f in mats)
    files = sorted(CACHE.glob("s*.npz"))
    g.check("54 cached participants", len(files) == 54, len(files))
    pd.DataFrame([dict(file=f.name, sha256=common.sha256(f)) for f in files]).to_csv(
        common.OUT / "o4_05_cache_manifest.csv", index=False
    )

    results = {}
    for name, montage in (("primary_C3C4", PRIMARY), ("reference_20ch", OPENBMI_REFERENCE)):
        rows = Parallel(n_jobs=8)(
            delayed(run_participant)(f, montage, "csp_lda", s["permutations"], participant_seed(s["seed"], f.stem)) for f in files
        )
        df = pd.DataFrame(rows).assign(montage=name, detected=lambda d: d.p < 0.05)
        df.to_csv(common.OUT / f"o4_05_cf_healthy_{name}.csv", index=False)
        results[name] = summarise(df)

    prim, ref = results["primary_C3C4"], results["reference_20ch"]
    g.check("leakage alarm: primary mean test accuracy <= 0.90", prim["mean_accuracy"] <= 0.90, prim["mean_accuracy"])
    g.check("at least 45 of 54 participants evaluable (primary)", prim["n_evaluable"] >= 45, prim["n_evaluable"], "review")
    g.check("reference montage mean accuracy plausible vs authors (0.60-0.85; authors 0.711)",
            0.60 <= ref["mean_accuracy"] <= 0.85, ref["mean_accuracy"], "review")  # fmt: skip
    g.check("primary sensitivity within the expected 0.45-0.60",
            prim["sensitivity"] is not None and 0.45 <= prim["sensitivity"] <= 0.60, prim["sensitivity"], "review")  # fmt: skip
    g.results |= results
    g.notes.append("Healthy participants only; sensitivity in DoC patients is unknown (no DoC MI data).")
    return g.finish()


if __name__ == "__main__":
    main()
