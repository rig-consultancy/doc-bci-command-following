"""O4.01: input verification. No analysis: hashes, counts, channel and file availability only.

Checks every upstream file (D3: re-run hashes), the 37-patient primary set, agreement between the O3 handover
and the O2 feature matrix, split-night and clean-window availability for Module 1, channel availability in the DoC
EDF headers (patient fields are never read), and the structure of the OpenBMI session-2 motor-imagery files.

Run:  PYTHONPATH=. .venv/bin/python -m src.o4.step01_verify_inputs
"""

from __future__ import annotations

import gc
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.io as sio

from src.o4 import common
from src.o4.common import Gate

P = common.PROTOCOL
INDEX = P["module1_monitoring"]["index"]
DOC_MONTAGE = P["module2_command_following"]["montages"]["secondary"]
# The 20 sensorimotor channels used by the OpenBMI authors for MI (Lee et al. 2019); clarification K1.
OPENBMI_REFERENCE = ["FC5", "FC3", "FC1", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
                     "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6"]  # fmt: skip
MIN_CLEAN_WINDOWS = 20  # Objective-1 rule D6, used by O2 inclusion and by report rule R0


def verify_checksum_list(sums: Path) -> tuple[int, list[str]]:
    """Verify a `shasum -a 256` list relative to its own folder; return (n files, list of failures)."""
    bad, n = [], 0
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        f = sums.parent / name
        n += 1
        if not f.exists() or common.sha256(f) != h:
            bad.append(name)
    return n, bad


def edf_channel_labels(path: Path) -> list[str]:
    """Signal labels from an EDF header. Only the label block is read; patient/recording fields are skipped."""
    with open(path, "rb") as fh:
        head = fh.read(256)
        ns = int(head[252:256])
        labels = fh.read(16 * ns)
    return [labels[i * 16 : (i + 1) * 16].decode("ascii", "replace").strip() for i in range(ns)]


def edf_patient_id(name: str) -> str:
    m = re.match(r"Patient[ _](\d+)_", name)
    if not m:
        raise ValueError(f"unexpected DoC file name: {name}")
    return f"P{int(m.group(1)):02d}"


def has_channel(labels: list[str], ch: str) -> bool:
    return any(lab == ch or lab.startswith(f"{ch}:") for lab in labels)


def openbmi_inventory(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(root.glob("s*"), key=lambda p: int(p.name[1:])):
        subj = int(d.name[1:])
        f = d / f"sess02_subj{subj:02d}_EEG_MI.mat"
        row = dict(participant=f"s{subj:02d}", file_exists=f.exists())
        if f.exists():
            m = sio.loadmat(f, squeeze_me=True, struct_as_record=False)
            for phase, key in (("train", "EEG_MI_train"), ("test", "EEG_MI_test")):
                e = m[key]
                classes = pd.Series(np.atleast_1d(e.y_class)).value_counts()
                chans = [str(c) for c in np.atleast_1d(e.chan)]
                row |= {
                    f"{phase}_fs": int(e.fs),
                    f"{phase}_n_channels": len(chans),
                    f"{phase}_n_trials": int(np.size(e.t)),
                    f"{phase}_n_left": int(classes.get("left", 0)),
                    f"{phase}_n_right": int(classes.get("right", 0)),
                    f"{phase}_minutes": round(e.x.shape[0] / e.fs / 60, 1),
                    f"{phase}_doc_montage_ok": all(c in chans for c in DOC_MONTAGE),
                    f"{phase}_reference_ok": all(c in chans for c in OPENBMI_REFERENCE),
                }
            del m
            gc.collect()
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> str:
    g = Gate("O4.01", "input verification", requires="O4.00")
    inp = P["inputs"]

    # A. Integrity of every upstream file fixed in the protocol
    manifest = []
    for obj in ("objective1", "objective2", "objective3"):
        root = common.upstream(obj)
        for key, expected in inp[obj].items():
            if not key.endswith("_sha256"):
                continue
            rel = inp[obj][key.removesuffix("_sha256")]
            f = root / rel
            got = common.sha256(f) if f.exists() else "MISSING"
            expected = common.D3_INPUTS[obj].get(key, expected)  # D3: re-run upstream files
            manifest.append(dict(objective=obj, file=rel, expected=expected, observed=got, ok=got == expected))
            g.check(f"hash {obj}:{rel}", got == expected, f"expected {expected[:12]}, got {got[:12]}")
    for obj, key in (("objective3", "final_checksums"), ("objective1", "harmonized_checksums")):
        n, bad = verify_checksum_list(common.upstream(obj) / inp[obj][key])
        g.check(f"all files in {obj} {inp[obj][key]} verify", not bad, f"{n} files, failures: {bad}")
        g.results[f"{obj}_checksum_files_verified"] = n - len(bad)
    windows_path = common.upstream("objective2") / "outputs/o2_03_doc_window_counts.csv"
    manifest.append(dict(objective="objective2", file="outputs/o2_03_doc_window_counts.csv", expected="(recorded here, K2)",
                         observed=common.sha256(windows_path), ok=True))  # fmt: skip
    pd.DataFrame(manifest).to_csv(common.OUT / "o4_01_input_manifest.csv", index=False)

    # B. Primary set (O3 handover) and agreement with O2
    o2 = pd.read_parquet(common.upstream("objective2") / inp["objective2"]["feature_matrix"])
    ho = pd.read_csv(common.upstream("objective3") / inp["objective3"]["handover"], keep_default_na=False, na_values=[""])
    counts = ho["group"].value_counts().to_dict()
    g.check(
        f"handover has {common.N_PRIMARY} unique patients",
        len(ho) == common.N_PRIMARY and ho["patient"].is_unique,
        f"{len(ho)} rows",
    )
    g.check("handover groups 11 MCS / 26 VS_UWS", counts == {"VS_UWS": common.N_VS_UWS, "MCS": common.N_MCS}, counts)
    need = ["p_mcs_oof_mean", "p_mcs_repeat_p2_5", "p_mcs_repeat_p97_5", "p_mcs_B1_oof"]
    g.check("handover has the Module-1 probability columns, no missing values", ho[need].notna().all().all(), need)
    probs = ho[need].to_numpy()
    g.check("handover probabilities lie in [0, 1]", bool(((probs >= 0) & (probs <= 1)).all()))
    ordered = (ho["p_mcs_repeat_p2_5"] <= ho["p_mcs_oof_mean"]) & (ho["p_mcs_oof_mean"] <= ho["p_mcs_repeat_p97_5"])
    g.check("repeat range contains the mean probability", bool(ordered.all()), f"{int((~ordered).sum())} exceptions", "review")
    joined = ho.set_index("patient").join(o2[[INDEX, "group", "diagnosis"]], rsuffix="_o2")
    g.check("handover labels equal O2 labels", bool((joined["group"] == joined["group_o2"]).all()))
    # Clarification K3: the feature-named handover columns are O3.08 per-patient contributions, not feature values.
    # The index VALUE is therefore taken from the frozen O2 matrix (its original source).
    contrib_path = common.upstream("objective3") / "outputs/o3_08_per_patient_contributions.csv"
    contrib = pd.read_csv(contrib_path, index_col=0)
    feat_cols = [c for c in contrib.columns if "__" in c]
    same = np.allclose(ho.set_index("patient")[feat_cols].to_numpy(), contrib.loc[ho["patient"], feat_cols].to_numpy())
    g.check("handover feature-named columns are the O3.08 contributions (K3)", same, f"{len(feat_cols)} columns compared")
    manifest.append(dict(objective="objective3", file="outputs/o3_08_per_patient_contributions.csv",
                         expected="(recorded here, K3)", observed=common.sha256(contrib_path), ok=True))  # fmt: skip
    pd.DataFrame(manifest).to_csv(common.OUT / "o4_01_input_manifest.csv", index=False)
    idx = o2.loc[ho["patient"], INDEX]
    g.check(
        f"index value from the O2 frozen matrix is present for all {common.N_PRIMARY}",
        bool(idx.notna().all()),
        f"{int(idx.notna().sum())}",
    )

    # C. Module-1 data: split-night halves and clean windows
    sn = pd.read_csv(common.upstream("objective2") / inp["objective2"]["split_night"])
    sn = sn[sn["key"] == INDEX].set_index("patient")
    win = pd.read_csv(windows_path)
    win = win[win["derivation"] == "C3-C4"].set_index("patient")
    prim = pd.DataFrame(index=ho["patient"])
    prim["group"] = ho.set_index("patient")["group"]
    prim["split_first"] = sn["first"].notna().reindex(prim.index, fill_value=False)
    prim["split_second"] = sn["second"].notna().reindex(prim.index, fill_value=False)
    prim["n_clean_C3C4"] = win["n_clean"].reindex(prim.index)
    prim["n_first"] = win["n_first"].reindex(prim.index)
    prim["n_second"] = win["n_second"].reindex(prim.index)
    g.check(f"split-night index available (both halves) for all {common.N_PRIMARY}",
            bool((prim["split_first"] & prim["split_second"]).all()),
            f"{int((prim['split_first'] & prim['split_second']).sum())} of {common.N_PRIMARY}")  # fmt: skip
    g.check(f"all {common.N_PRIMARY} have >= {MIN_CLEAN_WINDOWS} clean C3-C4 windows (rule R0 input)",
            bool((prim["n_clean_C3C4"] >= MIN_CLEAN_WINDOWS).all()), f"min {prim['n_clean_C3C4'].min()}")  # fmt: skip
    g.results["clean_windows_C3C4"] = prim["n_clean_C3C4"].describe()[["min", "50%", "max"]].to_dict()

    model = joblib.load(common.upstream("objective3") / inp["objective3"]["locked_model"])
    nf = getattr(model, "n_features_in_", None)
    g.check("O3 locked model loads with the pinned scikit-learn and expects 9 features", nf == 9, f"n_features_in_={nf}")

    # D. DoC raw EDF: channel availability (Module-2 null data)
    edfs = common.doc_edfs()
    g.check(f"{common.N_DOC} unique DoC EDF files present (duplicate P42 removed, D3)", len(edfs) == common.N_DOC, len(edfs))
    ch_rows = []
    for f in edfs:
        labels = edf_channel_labels(f)
        ch_rows.append(dict(patient=edf_patient_id(f.name), **{c: has_channel(labels, c) for c in DOC_MONTAGE}))
    ch = pd.DataFrame(ch_rows).set_index("patient")
    g.check("DoC patient IDs are unique", ch.index.is_unique)
    prim = prim.join(ch)
    prim["doc_primary_montage_ok"] = prim[["C3", "C4"]].all(axis=1)
    prim["doc_secondary_montage_ok"] = prim[DOC_MONTAGE].all(axis=1)
    g.check(f"all {common.N_DOC} DoC recordings contain F3 F4 C3 C4 O1 O2", bool(ch.all().all()), ch.sum().to_dict())
    g.check("every primary patient has an EDF with C3 and C4", bool(prim["doc_primary_montage_ok"].fillna(False).all()))
    prim.reset_index().to_csv(common.OUT / "o4_01_primary_set.csv", index=False)

    # E. OpenBMI session 2 (Module-2 development data)
    inv = openbmi_inventory(common.upstream("objective1") / inp["objective1"]["openbmi_session2"])
    inv.to_csv(common.OUT / "o4_01_openbmi_session2_inventory.csv", index=False)
    g.check("54 OpenBMI session-2 MI files present", len(inv) == 54 and bool(inv["file_exists"].all()), len(inv))
    for phase in ("train", "test"):
        balanced = (inv[f"{phase}_n_trials"] == 100) & (inv[f"{phase}_n_left"] == 50) & (inv[f"{phase}_n_right"] == 50)
        g.check(f"OpenBMI {phase}: 100 trials, 50 left / 50 right in every file", bool(balanced.all()))
        g.check(f"OpenBMI {phase}: 62 channels at 1000 Hz",
                bool(((inv[f"{phase}_n_channels"] == 62) & (inv[f"{phase}_fs"] == 1000)).all()))  # fmt: skip
        g.check(f"OpenBMI {phase}: DoC montage and 20 reference channels present",
                bool((inv[f"{phase}_doc_montage_ok"] & inv[f"{phase}_reference_ok"]).all()))  # fmt: skip

    # F. Data needed later (not required now)
    g.notes.append("BCI IV-2a raw and OpenBMI session 1 are on Google Drive, not on this Mac; needed only at O4.07/O4.08.")
    g.notes.append("Bath DoC MI data: access not granted (protocol inputs.external_bath).")
    g.results |= dict(n_primary=len(prim), groups=counts, n_doc_edf=len(edfs), n_openbmi=len(inv))
    return g.finish()


if __name__ == "__main__":
    main()
