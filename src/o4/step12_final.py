"""O4.12: final freeze. Copies the result tables into outputs/final with SHA-256 sums, checks that every step was
tagged, no step state is FAIL, the protocol hash is unchanged, and every number in the final documents is traced.

Run:  PYTHONPATH=. .venv/bin/python -m src.o4.step12_final
"""

from __future__ import annotations

import json
import shutil
import subprocess

from src.o4 import common
from src.o4.common import Gate

FINAL = common.OUT / "final"
TABLES = [
    "o4_01_primary_set.csv", "o4_02_patient_index.csv", "o4_02_group_summary.csv", "o4_03_reliability.csv",
    "o4_03_split_night_pairs.csv", "o4_04_null_false_change.csv", "o4_04_detection_curve.csv",
    "o4_05_cf_healthy_primary_C3C4.csv", "o4_05_cf_healthy_reference_20ch.csv", "o4_06_doc_null.csv",
    "o4_06_healthy_shuffled.csv", "o4_07_bciiv2a_primary_C3C4.csv", "o4_07_bciiv2a_reference_22ch.csv",
    "o4_07_cf_healthy_secondary_6ch.csv", "o4_07_doc_null_secondary_6ch.csv", "o4_08_cross_session.csv",
    "o4_08_cumulative.csv", "o4_09_decision_table.csv", "o4_10_fired_rules.csv", "o4_10_rule_distribution.csv",
    "o4_11_m1_variants.csv", "o4_11_m2_healthy_variants.csv", "o4_11_m2_doc_null_variants.csv",
]  # fmt: skip
DOCS = ["docs/OBJECTIVE4_REPORT.md", "docs/FRAMEWORK_CARD.md", "docs/manuscript/O4_MANUSCRIPT.md", "docs/thesis/CHAPTER_O4.md"]


def main() -> str:
    g = Gate("O4.12", "final freeze, report, manuscript, thesis chapter", requires="O4.11")
    FINAL.mkdir(exist_ok=True)
    for t in TABLES:
        shutil.copy2(common.OUT / t, FINAL / t)
    for f in ("config/o4_protocol.yaml", "docs/deviations.md"):
        shutil.copy2(common.ROOT / f, FINAL / (f.split("/")[-1]))
    files = sorted(p for p in FINAL.iterdir() if p.name != "SHA256SUMS")
    (FINAL / "SHA256SUMS").write_text("".join(f"{common.sha256(p)}  {p.name}\n" for p in files))
    g.check(f"{len(TABLES)} result tables frozen with SHA-256", len(files) == len(TABLES) + 2, len(files))

    tags = set(common.git("tag", "--list").split())
    missing = [f"O4.{i:02d}-approved" for i in range(12) if f"O4.{i:02d}-approved" not in tags]
    g.check("steps O4.00-O4.11 all tagged", not missing, missing)
    states = {p.stem: json.loads(p.read_text())["status"] for p in sorted(common.STATE.glob("O4_*.json")) if p.stem != "O4_12"}
    g.check("no step state is FAIL", "FAIL" not in states.values(), states)
    g.check(
        "protocol hash unchanged since freeze",
        common.PROTOCOL_SHA_PATH.read_text().split()[0] == common.sha256(common.PROTOCOL_PATH),
    )

    for d in DOCS:
        path = common.ROOT / d
        if not path.exists():
            g.check(f"document exists: {d}", False, "missing")
            continue
        r = subprocess.run([str(common.ROOT / ".venv/bin/python"), "scripts/audit_numbers.py", d], cwd=common.ROOT,
                           capture_output=True, text=True)  # fmt: skip
        g.check(
            f"every number traced: {d}", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:]
        )
    g.results |= dict(step_status=states, n_final_files=len(files))
    return g.finish()


if __name__ == "__main__":
    main()
