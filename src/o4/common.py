"""Shared paths, frozen protocol, gate bookkeeping and helpers for Objective 4.

Objectives 1-3 are read-only inputs (verified by SHA-256 in O4.01). Every gate writes state/O4_xx.json and
stops; the next gate refuses to run until the previous one has been approved (git tag O4.xx-approved).
No gate runs while config/o4_protocol.yaml is not FROZEN.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "state"
OUT = ROOT / "outputs"
REVIEW = ROOT / "docs" / "review"

PROTOCOL_PATH = ROOT / "config" / "o4_protocol.yaml"
PROTOCOL_SHA_PATH = ROOT / "config" / "o4_protocol.sha256"
PROTOCOL = yaml.safe_load(PROTOCOL_PATH.read_text())

# Deviation D3: Patient_42_VS.edf is a byte-identical copy of Patient_40_VS.edf, so P42 is removed everywhere and the
# upstream hashes come from the re-run Objectives 1-3 (config/d3_upstream_inputs.yaml). The frozen protocol is unchanged.
DUPLICATE_EXCLUDED_D3 = frozenset({"P42"})
D3_INPUTS = yaml.safe_load((ROOT / "config" / "d3_upstream_inputs.yaml").read_text())
N_DOC, N_PRIMARY, N_MCS, N_VS_UWS = 41, 37, 11, 26


def now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True).stdout.strip()


def upstream(name: str) -> Path:
    """Root folder of an upstream objective (objective1/objective2/objective3) as fixed in the protocol."""
    return Path(PROTOCOL["inputs"][name]["root"])


def doc_edfs() -> list[Path]:
    """The DoC EDF files without the duplicate recording (deviation D3)."""
    files = sorted((upstream("objective1") / PROTOCOL["inputs"]["objective1"]["doc_raw"]).glob("*.edf"))
    return [f for f in files if f"P{int(re.match(r'Patient[ _](\d+)_', f.name)[1]):02d}" not in DUPLICATE_EXCLUDED_D3]


def assert_protocol_frozen() -> None:
    if PROTOCOL.get("status") != "FROZEN" or not PROTOCOL_SHA_PATH.exists():
        raise RuntimeError("config/o4_protocol.yaml is not FROZEN; no Objective-4 step may run")
    if PROTOCOL_SHA_PATH.read_text().split()[0] != sha256(PROTOCOL_PATH):
        raise RuntimeError("config/o4_protocol.yaml hash changed after the freeze; log a deviation first")


def assert_approved(gate: str) -> None:
    """Human-in-the-loop gate: the previous step must carry an approval tag."""
    if f"{gate}-approved" not in git("tag", "--list").split():
        raise RuntimeError(f"{gate} has not been approved (missing git tag {gate}-approved)")


class Gate:
    """Records explicit numerical checks for one Objective-4 step and writes state/O4_xx.json.

    status = FAIL if a 'fail' check failed, REVIEW if a 'review' check failed, else PASS.
    Whatever the status, the step then waits for human approval.
    """

    def __init__(self, gid: str, title: str, requires: str | None = None):
        self.gid, self.title, self.requires = gid, title, requires
        self.checks: list[dict] = []
        self.results: dict = {}
        self.notes: list[str] = []
        self.started = now()
        assert_protocol_frozen()
        if requires:
            assert_approved(requires)
        for d in (STATE, OUT, REVIEW):
            d.mkdir(parents=True, exist_ok=True)

    def check(self, name: str, ok: bool, detail="", severity: str = "fail") -> bool:
        self.checks.append(dict(name=name, ok=bool(ok), severity=severity, detail=str(detail)))
        return bool(ok)

    def finish(self) -> str:
        failed = [c for c in self.checks if not c["ok"]]
        status = "FAIL" if any(c["severity"] == "fail" for c in failed) else "REVIEW" if failed else "PASS"
        rec = dict(
            stage=self.gid,
            title=self.title,
            status=status,
            decision="awaiting human approval",
            started=self.started,
            finished=now(),
            requires=self.requires,
            checks=self.checks,
            results=self.results,
            notes=self.notes,
            protocol_sha256=sha256(PROTOCOL_PATH),
        )
        path = STATE / f"{self.gid.replace('.', '_')}.json"
        path.write_text(json.dumps(rec, indent=2, default=_json_default))
        print(f"== {self.gid} {self.title}: {status} ({sum(c['ok'] for c in self.checks)}/{len(self.checks)} checks passed)")
        for c in failed:
            print(f"   [{c['severity'].upper()}] {c['name']}: {c['detail'][:300]}")
        return status


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
