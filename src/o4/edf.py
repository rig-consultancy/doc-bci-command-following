"""Minimal EDF/EDF+ reader at native rates, copied unchanged in logic from Objective 1 (src/o1/edf_native.py, commit d45d7f8).

MNE's EDF reader resamples all signals to the highest rate in the file. For the
DoC recordings channels have different native rates (e.g. EEG 128 Hz, EOG/EMG
256 Hz, and at least one reported 32 Hz channel), so provenance-preserving
harmonization needs every signal at the rate it was actually sampled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class EDFSignal:
    label: str
    transducer: str
    phys_dim: str
    phys_min: float
    phys_max: float
    dig_min: int
    dig_max: int
    prefilter: str
    n_per_record: int
    sfreq: float
    data: np.ndarray | None = field(default=None, repr=False)  # physical units (as phys_dim)


@dataclass
class EDFFile:
    path: Path
    version: str
    patient_id: str
    recording_id: str
    startdate: str
    starttime: str
    header_bytes: int
    reserved: str
    n_records: int
    record_duration: float
    signals: list[EDFSignal]
    file_size: int
    expected_size: int


def _s(b: bytes) -> str:
    return b.decode("latin-1").strip()


def read_header(path: str | Path) -> EDFFile:
    path = Path(path)
    with open(path, "rb") as fh:
        h = fh.read(256)
        ns = int(_s(h[252:256]))
        sh = fh.read(ns * 256)
    fields = [
        ("label", 16),
        ("transducer", 80),
        ("phys_dim", 8),
        ("phys_min", 8),
        ("phys_max", 8),
        ("dig_min", 8),
        ("dig_max", 8),
        ("prefilter", 80),
        ("n_per_record", 8),
        ("reserved", 32),
    ]
    off, cols = 0, {}
    for name, w in fields:
        cols[name] = [_s(sh[off + i * w : off + (i + 1) * w]) for i in range(ns)]
        off += ns * w
    n_records = int(_s(h[236:244]))
    rec_dur = float(_s(h[244:252]))
    sigs = []
    for i in range(ns):
        n = int(cols["n_per_record"][i])
        sigs.append(
            EDFSignal(
                label=cols["label"][i],
                transducer=cols["transducer"][i],
                phys_dim=cols["phys_dim"][i],
                phys_min=float(cols["phys_min"][i]),
                phys_max=float(cols["phys_max"][i]),
                dig_min=int(cols["dig_min"][i]),
                dig_max=int(cols["dig_max"][i]),
                prefilter=cols["prefilter"][i],
                n_per_record=n,
                sfreq=n / rec_dur if rec_dur > 0 else float("nan"),
            )
        )
    hdr_bytes = int(_s(h[184:192]))
    rec_samples = sum(s.n_per_record for s in sigs)
    return EDFFile(
        path=path,
        version=_s(h[0:8]),
        patient_id=_s(h[8:88]),
        recording_id=_s(h[88:168]),
        startdate=_s(h[168:176]),
        starttime=_s(h[176:184]),
        header_bytes=hdr_bytes,
        reserved=_s(h[192:236]),
        n_records=n_records,
        record_duration=rec_dur,
        signals=sigs,
        file_size=path.stat().st_size,
        expected_size=hdr_bytes + 2 * rec_samples * n_records,
    )


def read_edf(path: str | Path, labels: list[str] | None = None) -> EDFFile:
    """Read header and signals (physical units) at native rates. Annotation signals are skipped."""
    e = read_header(path)
    rec_samples = sum(s.n_per_record for s in e.signals)
    n_rec = e.n_records
    avail = (e.file_size - e.header_bytes) // (2 * rec_samples)
    if n_rec < 0 or n_rec > avail:  # -1 (unknown) or truncated file: use complete records only
        n_rec = avail
    raw = np.fromfile(e.path, dtype="<i2", offset=e.header_bytes, count=n_rec * rec_samples)
    raw = raw.reshape(n_rec, rec_samples)
    off = 0
    for s in e.signals:
        n = s.n_per_record
        if s.label.startswith("EDF Annotations") or (labels is not None and s.label not in labels):
            off += n
            continue
        dig = raw[:, off : off + n].reshape(-1).astype(np.float64)
        gain = (s.phys_max - s.phys_min) / (s.dig_max - s.dig_min)
        s.data = (dig - s.dig_min) * gain + s.phys_min
        off += n
    e.n_records = n_rec
    return e


def to_volts(sig: EDFSignal) -> float:
    d = sig.phys_dim.lower().replace("µ", "u")
    return {"uv": 1e-6, "mv": 1e-3, "v": 1.0, "nv": 1e-9}.get(d, np.nan)
