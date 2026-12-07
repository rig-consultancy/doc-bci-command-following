"""Internal review 5: recompute the DoC dataset reconciliation (Supplement S4, Table S3) from the raw files and check
recording independence beyond byte identity.

Checks
1. Number of EDF files obtained; byte-identical pairs (SHA-256 of the whole file).
2. Patient numbers: unique after removing the duplicate.
3. Signal identity: SHA-256 of the C3 and C4 sample data per file (ignores the header), to find recordings that are
   the same EEG under different headers; and the maximum correlation of the first 10 min of C3 between any two files,
   to find partial copies or overlapping segments.
4. Diagnosis counts from the file names, overall and among the evaluable recordings.

Run: OMP_NUM_THREADS=1 ../.venv/bin/python posthoc_reconciliation.py -> tables/reconciliation.csv
"""

import hashlib
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from src.o4 import common  # noqa: E402
from src.o4.edf import read_edf  # noqa: E402

TEN_MIN = 128 * 600


def main() -> pd.DataFrame:
    raw_dir = common.upstream("objective1") / common.PROTOCOL["inputs"]["objective1"]["doc_raw"]
    files = sorted(raw_dir.glob("*.edf"))
    pid = {f: int(re.match(r"Patient[ _](\d+)_", f.name)[1]) for f in files}
    dx = {f: f.name.rsplit("_", 1)[-1][:-4] for f in files}
    fhash = {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    byte_dups = [(pid[a], pid[b]) for a, b in combinations(files, 2) if fhash[a] == fhash[b]]
    kept = common.doc_edfs()
    sig_hash, c3 = {}, {}
    for f in kept:
        e = read_edf(f, labels=["C3", "C4"])
        h = hashlib.sha256()
        for s in sorted(e.signals, key=lambda s: s.label):
            if s.label in ("C3", "C4"):
                h.update(np.asarray(s.data).tobytes())
                if s.label == "C3" and s.sfreq == 128:
                    c3[f] = np.asarray(s.data[:TEN_MIN], float)
        sig_hash[f] = h.hexdigest()
    sig_dups = [(pid[a], pid[b]) for a, b in combinations(kept, 2) if sig_hash[a] == sig_hash[b]]
    max_r, max_pair = 0.0, None
    for a, b in combinations(c3, 2):
        n = min(len(c3[a]), len(c3[b]))
        r = abs(np.corrcoef(c3[a][:n], c3[b][:n])[0, 1])
        if r > max_r:
            max_r, max_pair = r, (pid[a], pid[b])
    ev = set(pd.read_csv(common.OUT / "o4_06_doc_null.csv").query("evaluable == True").patient)
    ev_files = [f for f in kept if f"P{pid[f]:02d}" in ev]
    n_uws = lambda fs: sum(dx[f] == "VS" for f in fs)  # noqa: E731
    rows = [
        ("EDF files obtained", len(files)),
        ("byte-identical pairs", "; ".join(f"P{a}=P{b}" for a, b in byte_dups) or "none"),
        ("unique recordings", len(kept)),
        ("unique patient numbers among unique recordings", len({pid[f] for f in kept})),
        ("recordings with identical C3/C4 sample data (other than the byte duplicate)", len(sig_dups)),
        ("max |r| of the first 10 min of C3 between two recordings", f"{max_r:.3f} (P{max_pair[0]}, P{max_pair[1]})"),
        ("UWS / MCS among unique recordings", f"{n_uws(kept)} / {len(kept) - n_uws(kept)}"),
        ("evaluable recordings", len(ev_files)),
        ("UWS / MCS among evaluable recordings", f"{n_uws(ev_files)} / {len(ev_files) - n_uws(ev_files)}"),
    ]
    d = pd.DataFrame(rows, columns=["check", "result"])
    d.to_csv(HERE / "tables" / "reconciliation.csv", index=False)
    print(d.to_string(index=False))
    return d


if __name__ == "__main__":
    main()
