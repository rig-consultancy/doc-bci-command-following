"""O4.11: robustness of all three modules (protocol `robustness`). Descriptive; no primary result is replaced.

M1: ICC(3,1) instead of ICC(2,1) for the MDC; log-scale MDC; without the 3 largest |half-night differences|;
    slowing_ratio__C3-C4 as the index (ICC, MDC relative to its spread).
M2: secondary detector (band power + LR) on C3/C4; epoch 0.5-3.5 s; rejection 100 and 200 microvolt; DoC null with 100
    and 400 pseudo-trials; DoC null from the first and the second half of the night separately. For each healthy
    variant: sensitivity; for each DoC variant: false-alarm rate (secondary and reference montages: O4.05/O4.07).
M3: rule distribution of report sets B and C when MDC95 is doubled (allowance for unknown between-day noise).

Run:  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m src.o4.step11_robustness
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.o4 import common
from src.o4.common import Gate
from src.o4.step01_verify_inputs import edf_patient_id
from src.o4.step03_reliability import Z, error_stats, icc
from src.o4.step05_cf_healthy import CACHE, cache_participant, participant_seed, run_participant, summarise
from src.o4.step06_false_alarms import doc_null, rate

P = common.PROTOCOL
PRIMARY = P["module2_command_following"]["montages"]["primary"]
EPOCH_LONG = (0.5, 3.5)
CACHE_LONG = common.ROOT / "data" / "mi_cache" / "openbmi_s2_epoch05_35"


def m1_variants() -> pd.DataFrame:
    sn = pd.read_csv(common.upstream("objective2") / P["inputs"]["objective2"]["split_night"])
    pairs = pd.read_csv(common.OUT / "o4_03_split_night_pairs.csv")
    y = pairs[["first", "second"]].to_numpy(float)
    base = error_stats(y)
    rows = [dict(variant="primary ICC(2,1)", **{k: base[k] for k in ("icc21", "sem", "mdc95")})]
    icc31 = icc(y)[1]
    sem31 = base["sd_pooled"] * np.sqrt(1 - icc31)
    rows.append(dict(variant="ICC(3,1)", icc21=icc31, sem=sem31, mdc95=Z * np.sqrt(2) * sem31))
    lg = error_stats(np.log(y))
    rows.append(dict(variant="log scale (MDC as ratio)", icc21=lg["icc21"], sem=lg["sem"], mdc95=float(np.exp(lg["mdc95"]))))
    d = np.abs(y[:, 1] - y[:, 0])
    keep = np.argsort(d)[:-3]
    t = error_stats(y[keep])
    rows.append(dict(variant="without 3 largest differences", **{k: t[k] for k in ("icc21", "sem", "mdc95")}))
    sr = sn[sn.key == "slowing_ratio__C3-C4"].set_index("patient").loc[pairs.patient, ["first", "second"]].to_numpy(float)
    s = error_stats(sr)
    rows.append(dict(variant="index = slowing_ratio__C3-C4", **{k: s[k] for k in ("icc21", "sem", "mdc95")}))
    df = pd.DataFrame(rows)
    df["mdc95_over_sd"] = [base["mdc95"] / base["sd_pooled"], (Z * np.sqrt(2) * sem31) / base["sd_pooled"], np.nan,
                           t["mdc95"] / t["sd_pooled"], s["mdc95"] / s["sd_pooled"]]  # fmt: skip
    return df


def healthy_variants(n_perm: int, seed: int) -> pd.DataFrame:
    root = common.upstream("objective1") / P["inputs"]["objective1"]["openbmi_session2"]
    mats = sorted(root.glob("s*/sess02_subj*_EEG_MI.mat"), key=lambda p: int(p.parent.name[1:]))
    Parallel(n_jobs=3)(delayed(cache_participant)(f, CACHE_LONG / f"s{int(f.parent.name[1:]):02d}.npz", EPOCH_LONG) for f in mats)
    variants = {
        "secondary detector (band power + LR)": (CACHE, dict(detector="bandpower_lr")),
        "epoch 0.5-3.5 s": (CACHE_LONG, {}),
        "rejection 100 microvolt": (CACHE, dict(threshold=100.0)),
        "rejection 200 microvolt": (CACHE, dict(threshold=200.0)),
    }
    out = []
    for name, (cache, kw) in variants.items():
        det = kw.pop("detector", "csp_lda")
        files = sorted(cache.glob("s*.npz"))
        rows = Parallel(n_jobs=8)(
            delayed(run_participant)(f, PRIMARY, det, n_perm, participant_seed(seed, f.stem), **kw) for f in files
        )
        out.append(dict(variant=name, **summarise(pd.DataFrame(rows))))
    return pd.DataFrame(out)


def doc_variants(n_perm: int, seed: int) -> pd.DataFrame:
    win = pd.read_parquet(common.upstream("objective2") / "outputs/o2_03_doc_windows.parquet")
    edfs = common.doc_edfs()
    variants = {
        "secondary detector (band power + LR)": dict(detector="bandpower_lr"),
        "epoch 0.5-3.5 s": dict(epoch=EPOCH_LONG),
        "rejection 100 microvolt": dict(threshold=100.0),
        "rejection 200 microvolt": dict(threshold=200.0),
        "100 pseudo-trials": dict(n_trials=100),
        "400 pseudo-trials": dict(n_trials=400),
        "first half of the night only": dict(phase_part="first"),
        "second half of the night only": dict(phase_part="second"),
    }
    out = []
    for name, kw in variants.items():
        rows = Parallel(n_jobs=6)(
            delayed(doc_null)(f, win, PRIMARY, seed + 500_000 + int(edf_patient_id(f.name)[1:]), n_perm, **kw) for f in edfs
        )
        r = rate(pd.DataFrame(rows).sort_values("patient"))
        out.append(dict(variant=name, **{k: v for k, v in r.items() if k != "false_alarm_ids"},
                        false_alarm_ids=",".join(r["false_alarm_ids"])))  # fmt: skip
    return pd.DataFrame(out)


def m3_doubled_mdc() -> dict:
    fired = pd.read_csv(common.OUT / "o4_10_fired_rules.csv")
    pairs = pd.read_csv(common.OUT / "o4_03_split_night_pairs.csv").set_index("patient")
    mdc = json.loads((common.STATE / "O4_03.json").read_text())["results"]["linear"]["mdc95"]
    out = {}
    for set_name, add in (("B_followup_no_change", 0.0), ("C_followup_simulated_change", 2 * mdc)):
        change = (pairs["second"] + add - pairs["first"]).abs()
        out[set_name] = dict(
            r2_with_mdc95=int(fired.loc[fired.set == set_name, "R2_change"].fillna(False).astype(bool).sum()),
            r2_with_2x_mdc95=int((change > 2 * mdc).sum()),
            n=len(change),
        )
    return out


def main() -> str:
    g = Gate("O4.11", "robustness of all modules", requires="O4.10")
    s = P["settings"]
    m1 = m1_variants()
    m1.to_csv(common.OUT / "o4_11_m1_variants.csv", index=False)
    h = healthy_variants(s["permutations"], s["seed"])
    h.to_csv(common.OUT / "o4_11_m2_healthy_variants.csv", index=False)
    d = doc_variants(s["permutations"], s["seed"])
    d.to_csv(common.OUT / "o4_11_m2_doc_null_variants.csv", index=False)
    m3 = m3_doubled_mdc()

    g.check("M1: all ICC variants >= 0.80", bool((m1.icc21 >= 0.80).all()), m1.icc21.round(3).tolist(), "review")
    g.check(
        "M2: no DoC variant has false alarms > 10 %",
        bool((d.rate <= 0.10).all()),
        d[["variant", "rate"]].to_dict("records"),
        "review",
    )
    g.check("M2: no healthy variant has mean accuracy > 0.90 (leakage alarm)", bool((h.mean_accuracy <= 0.90).all()))
    g.check("M3: doubling MDC never increases R2 counts", all(v["r2_with_2x_mdc95"] <= v["r2_with_mdc95"] for v in m3.values()))
    g.results |= dict(m1=m1.round(5).to_dict("records"), m2_healthy=h.to_dict("records"), m2_doc=d.to_dict("records"), m3=m3)
    return g.finish()


if __name__ == "__main__":
    main()
