"""Trace every number in a document (Markdown or plain text) to a real Objective-4 output.

Sources: output tables, step records (state/*.json), the frozen protocol and addendum, the deviation log, the
review documents, the lock file and verified references. A number is traced if, after normalisation, it occurs in
the sources either as written or as any source value rounded to the same number of decimals (also as a percentage).
Usage: python scripts/audit_numbers.py <document> [<document> ...]   Exit code 1 if any number is untraced.
"""

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
_INP = yaml.safe_load((ROOT / "config/o4_protocol.yaml").read_text())["inputs"]
O2, O3 = Path(_INP["objective2"]["root"]), Path(_INP["objective3"]["root"])  # absolute upstream roots (correction C2)
SRC = [ROOT / "config/o4_protocol.yaml", ROOT / "docs/deviations.md",
       ROOT / "requirements-lock.txt", ROOT / "docs/literature/o4_references.json",
       O3 / "docs/OBJECTIVE3_REPORT.md", O3 / "docs/manuscript/references_o3.json",
       O2 / "docs/OBJECTIVE2_REPORT.md"]  # fmt: skip
SRC += sorted((ROOT / "outputs").glob("*.json"))
SRC += sorted((ROOT / "outputs").glob("*.csv")) + sorted((ROOT / "outputs/final").glob("*.csv"))
SRC += sorted((ROOT / "outputs/o4_10_reports").glob("*/*.json"))
SRC += sorted((ROOT / "state").glob("*.json"))
NUM = re.compile(r"(?<![\w.])[-+−]?\d+(?:\.\d+)?")


def norm(s: str) -> str:
    return s.replace("−", "-").replace(",", "").lstrip("+")


def source_pool() -> tuple[str, list[float]]:
    missing = [str(p) for p in SRC if not p.exists()]
    if missing:  # a missing source must never silently weaken the audit (correction C2)
        raise FileNotFoundError(f"audit sources missing: {missing}")
    text = "\n".join(p.read_text(errors="ignore") for p in SRC)
    vals = []
    for m in NUM.finditer(text.replace("−", "-")):
        try:
            vals.append(float(m.group(0)))
        except ValueError:
            pass
    for p in sorted((ROOT / "state").glob("*.json")):
        json.loads(p.read_text())  # must parse
    return norm(text), vals


def traced(tok: str, pool: str, vals: list[float]) -> bool:
    t = norm(tok)
    if t in pool or t.lstrip("-") in pool:
        return True
    dec = len(t.split(".")[1]) if "." in t else 0
    x = float(t)
    for v in vals:
        for cand in (v, 100 * v):
            if round(cand, dec) == x or round(abs(cand), dec) == abs(x):
                return True
    return False


def audit(path: Path, pool: str, vals: list[float]) -> list[str]:
    body = path.read_text()
    body = re.sub(
        r"doi:\S+|https?://\S+|O[34][._]\d\d|O[1-4]\b|K\d+\b|s\d\d\b|A0\d|FS[1-3]|[BDKCRH]\d\b|\b(19|20)\d\d\b|P\d\d|\d+(st|nd|rd|th)\b",
        " ",
        body,
    )
    toks = sorted(set(NUM.findall(body)), key=lambda s: float(norm(s)))
    small = {str(i) for i in range(0, 16)}
    bad = [t for t in toks if norm(t).lstrip("-") not in small and not traced(t, pool, vals)]
    print(f"{path.name}: {len(toks)} distinct numbers, {len(toks) - len(bad)} traced")
    for t in bad:
        m = re.search(rf".{{0,60}}{re.escape(t)}.{{0,40}}", body)
        print(f"  UNTRACED {t}: ...{m.group(0).strip() if m else ''}...")
    return bad


if __name__ == "__main__":
    pool, vals = source_pool()
    failures = sum(len(audit(Path(a), pool, vals)) for a in sys.argv[1:])
    sys.exit(1 if failures else 0)
