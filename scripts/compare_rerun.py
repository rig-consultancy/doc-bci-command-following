"""Compare a full re-run of Objective 4 (in a clean clone) with the committed results.

Every CSV in outputs/ (and outputs/final/) must be identical (exact for text, numbers within 1e-12), every step's
status, check outcomes and results must match, and every report must be byte-identical.
Usage: python scripts/compare_rerun.py <clone root>   (exit code 1 on any difference)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def same_csv(a: Path, b: Path) -> str:
    x, y = pd.read_csv(a, keep_default_na=False), pd.read_csv(b, keep_default_na=False)
    if list(x.columns) != list(y.columns) or len(x) != len(y):
        return f"shape/columns differ {x.shape} vs {y.shape}"
    for c in x.columns:
        u, v = x[c], y[c]
        if pd.api.types.is_numeric_dtype(u) and pd.api.types.is_numeric_dtype(v):
            if not np.allclose(u.to_numpy(float), v.to_numpy(float), rtol=0, atol=1e-12, equal_nan=True):
                return f"column {c} differs (max {np.nanmax(np.abs(u.to_numpy(float) - v.to_numpy(float))):.3g})"
        elif not (u.astype(str) == v.astype(str)).all():
            return f"column {c} differs"
    return ""


def main(clone: Path) -> int:
    bad, n = [], 0
    for rel in sorted(p.relative_to(ROOT) for p in (ROOT / "outputs").rglob("*.csv")):
        n += 1
        other = clone / rel
        msg = "missing in re-run" if not other.exists() else same_csv(ROOT / rel, other)
        if msg:
            bad.append(f"{rel}: {msg}")
    reports = sorted((ROOT / "outputs/o4_10_reports").glob("*/*.md"))
    diff_rep = [r.name for r in reports if r.read_bytes() != (clone / r.relative_to(ROOT)).read_bytes()]
    if diff_rep:
        bad.append(f"{len(diff_rep)} reports differ: {diff_rep[:5]}")
    for s in sorted((ROOT / "state").glob("O4_*.json")):
        a, b = json.loads(s.read_text()), json.loads((clone / "state" / s.name).read_text())
        if a["status"] != b["status"] or [c["ok"] for c in a["checks"]] != [c["ok"] for c in b["checks"]]:
            bad.append(f"{s.name}: status/checks differ ({a['status']} vs {b['status']})")
        ra, rb = dict(a["results"]), dict(b["results"])
        for k in ("free_gb_at_end",):  # machine state, not a result
            ra.pop(k, None), rb.pop(k, None)
        if json.dumps(ra, sort_keys=True) != json.dumps(rb, sort_keys=True):
            bad.append(f"{s.name}: results differ")
    print(f"{n} CSV tables, {len(reports)} reports, {len(list((ROOT / 'state').glob('O4_*.json')))} step records compared")
    for b in bad:
        print("DIFF", b)
    print("IDENTICAL" if not bad else f"{len(bad)} differences")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
