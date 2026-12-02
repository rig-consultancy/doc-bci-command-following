"""O4.08: Module 2 cross-session personalisation (OpenBMI session 1 -> session 2).

Scenario: a detector calibrated on one day is used on a later day. For each of the 54 participants:
- S2 within-session (O4.05 result, reference): train on session-2 offline phase -> test on session-2 online phase;
- cross-session: train on all 200 session-1 trials -> test on the same session-2 online phase;
- cumulative: train on session 1 + session-2 offline phase (300 trials) -> same session-2 online test.
Same preprocessing, detector (CSP + shrinkage LDA, C3/C4) and permutation rule (clarification K9).
Session-1 files are streamed one at a time from the Google Drive copy (local disk is too small for all 21 GB);
only the small preprocessed epochs are kept (data/mi_cache/openbmi_s1). A free-space guard stops the step safely.

Run:  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m src.o4.step08_cross_session
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.o4 import common, mi
from src.o4.common import Gate
from src.o4.step05_cf_healthy import CACHE, cache_participant, evaluable, load_cached, participant_seed, summarise
from src.o4.step07_replication_montages import mcnemar

P = common.PROTOCOL
PRIMARY = P["module2_command_following"]["montages"]["primary"]
DRIVE_S1 = Path(os.environ.get("O4_OPENBMI_S1_DIR", "data/raw/openbmi/session1"))  # OpenBMI session-1 .mat files
CACHE_S1 = common.ROOT / "data" / "mi_cache" / "openbmi_s1"
MIN_FREE_GB = 4.0


def free_gb() -> float:
    return shutil.disk_usage(common.ROOT).free / 1e9


def stream_cache(n_subjects: int = 54, wait_s: int = 600) -> list[str]:
    """Cache session-1 epochs one participant at a time; wait for Drive cache eviction if disk space runs low."""
    missing = []
    for k in range(1, n_subjects + 1):
        out = CACHE_S1 / f"s{k:02d}.npz"
        if out.exists():
            continue
        waited = 0
        while free_gb() < MIN_FREE_GB and waited < wait_s:
            time.sleep(30)
            waited += 30
        if free_gb() < MIN_FREE_GB:
            missing.append(out.stem)
            continue
        src = DRIVE_S1 / f"s{k}" / f"sess01_subj{k:02d}_EEG_MI.mat"
        try:
            cache_participant(src, out)
        except (OSError, KeyError, ValueError) as exc:
            print(f"{out.stem}: {exc}")
            missing.append(out.stem)
    return missing


def run(name: str, montage: list[str], n_perm: int, seed: int) -> dict:
    s2 = load_cached(CACHE / f"{name}.npz", montage)
    s1 = load_cached(CACHE_S1 / f"{name}.npz", montage)
    Xte, yte, _ = s2["test"]
    s1X = np.concatenate([s1["train"][0], s1["test"][0]])
    s1y = np.concatenate([s1["train"][1], s1["test"][1]])
    row = dict(participant=name, n_s1=len(s1y), n_s2_train=len(s2["train"][1]), n_test=len(yte))
    out = {}
    for scen, (X, y) in {
        "cross_session": (s1X, s1y),
        "cumulative": (np.concatenate([s1X, s2["train"][0]]), np.concatenate([s1y, s2["train"][1]])),
    }.items():
        if not (evaluable(y) and evaluable(yte)):
            out[scen] = dict(participant=name, evaluable=False)
            continue
        r = mi.evaluate(X, y, Xte, yte, "csp_lda", n_perm, np.random.default_rng(seed))
        out[scen] = row | dict(evaluable=True) | r
    return out


def main() -> str:
    g = Gate("O4.08", "Module 2: cross-session personalisation", requires="O4.07")
    s = P["settings"]
    g.check("Drive copy of OpenBMI session 1 reachable", DRIVE_S1.exists(), str(DRIVE_S1))
    missing = stream_cache()
    files = sorted(CACHE_S1.glob("s*.npz"))
    g.check("54 session-1 participants cached", len(files) == 54 and not missing, f"{len(files)} cached, missing {missing}")
    pd.DataFrame([dict(file=f.name, sha256=common.sha256(f)) for f in files]).to_csv(
        common.OUT / "o4_08_cache_manifest_s1.csv", index=False
    )
    res = Parallel(n_jobs=8)(
        delayed(run)(f.stem, PRIMARY, s["permutations"], participant_seed(s["seed"], f.stem) + 3) for f in files
    )
    within = pd.read_csv(common.OUT / "o4_05_cf_healthy_primary_C3C4.csv").assign(scenario="within_session_s2")
    summary = {"within_session_s2": summarise(within)}
    tables = {}
    for scen in ("cross_session", "cumulative"):
        df = pd.DataFrame([r[scen] for r in res]).assign(scenario=scen)
        df.to_csv(common.OUT / f"o4_08_{scen}.csv", index=False)
        summary[scen] = summarise(df)
        tables[scen] = df.set_index("participant")
    w = within.set_index("participant")
    for scen, df in tables.items():
        both = w.index.intersection(df.index)
        summary[f"within_vs_{scen}"] = mcnemar(w.loc[both, "p"] < 0.05, df.loc[both, "p"] < 0.05)
        summary[f"{scen}_mean_accuracy_change"] = round(float((df.loc[both, "accuracy"] - w.loc[both, "accuracy"]).mean()), 4)
    g.check("leakage alarm: cross-session mean accuracy <= 0.90", summary["cross_session"]["mean_accuracy"] <= 0.90,
            summary["cross_session"]["mean_accuracy"])  # fmt: skip
    g.results |= summary | dict(free_gb_at_end=round(free_gb(), 1))
    return g.finish()


if __name__ == "__main__":
    main()
