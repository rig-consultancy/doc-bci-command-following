"""O4.10: Module 3 per-patient reports, language and number audits, DECIDE-AI mapping.

Report sets (protocol module3_report.evaluation; clarification K10):
- A "baseline": the 37 primary patients as recorded (no previous recording; command-following not assessed);
- B "follow-up, no true change": previous = first half of the night, current = second half (from O4.03/O4.04);
- C "follow-up, simulated change": as B, with a true change of +2 x MDC95 added to the second half (O4.04 design).
Each report is Markdown plus a JSON sidecar listing every printed number with its source; each set is also rendered as
one PDF with one page per patient. Audits: 0 forbidden phrases; every number in every report traced to a source value.

Run:  PYTHONPATH=. .venv/bin/python -m src.o4.step10_reports
"""

from __future__ import annotations

import json
import re
import subprocess

import numpy as np
import pandas as pd

from src.o4 import common, report
from src.o4.common import Gate

OUTDIR = common.OUT / "o4_10_reports"
FIXED_TOKENS = {"1", "2", "3", "4", "5", "37", "95", "0.500", "-", "3-C4"}  # headings, cohort size, MDC95, C3-C4
NUM_RE = re.compile(r"(?<![A-Za-z0-9.])[-+]?\d+(?:\.\d+)?")


def percentile_in(cohort: np.ndarray, v: float) -> float:
    """Mid-rank percentile of a value relative to the cohort (same definition as O4.02, K4)."""
    below, equal = (cohort < v).sum(), (cohort == v).sum()
    return 100.0 * (below + 0.5 * equal) / len(cohort)


def build_inputs(set_name: str, idx: pd.DataFrame, prim: pd.DataFrame, pairs: pd.DataFrame, mdc: float) -> list:
    cohort = idx.index_value.to_numpy()
    out = []
    for r in idx.itertuples():
        base = dict(patient=r.patient, n_clean_windows=int(prim.loc[r.patient, "n_clean_C3C4"]),
                    p_primary_mean=r.p_mcs_oof_mean, p_primary_low=r.p_mcs_repeat_p2_5,
                    p_primary_high=r.p_mcs_repeat_p97_5, p_b1=r.p_mcs_B1_oof, mdc95=mdc)  # fmt: skip
        if set_name == "A_baseline":
            x = dict(index_value=r.index_value, cohort_percentile=r.cohort_percentile, previous_index=None)
        else:
            first, second = pairs.loc[r.patient, "first"], pairs.loc[r.patient, "second"]
            cur = second + (2 * mdc if set_name == "C_followup_simulated_change" else 0.0)
            x = dict(index_value=cur, cohort_percentile=percentile_in(cohort, cur), previous_index=first)
        out.append(report.PatientInput(**base, **x))
    return out


def audit_numbers(text: str, x: report.PatientInput, printed: list[dict]) -> list[str]:
    """Numbers in the text must be a printed (recorded) value, a formatted input used in a rule reason, or fixed."""
    allowed = {p["printed"] for p in printed} | FIXED_TOKENS
    vals = [v for v in report.as_dict(x).values() if isinstance(v, int | float) and v is not None]
    if x.previous_index is not None:
        vals.append(abs(x.index_value - x.previous_index))
    for v in vals:
        allowed |= {format(v, f) for f in (".0f", ".2f", ".3f", ".4f")} | {str(v)}
    toks = [t.lstrip("+") for t in NUM_RE.findall(text)]
    return [t for t in toks if t not in allowed and t.lstrip("-") not in allowed]


def to_pdf(md_files: list, pdf) -> bool:
    joined = pdf.with_suffix(".md")
    joined.write_text("\n\n\\newpage\n\n".join(f.read_text() for f in md_files))
    r = subprocess.run(["pandoc", str(joined), "-o", str(pdf), "--pdf-engine=tectonic",
                        "-V", "geometry:margin=2cm", "-V", "fontsize=10pt"], capture_output=True, text=True)  # fmt: skip
    joined.unlink()
    return r.returncode == 0 and pdf.exists()


def pdf_pages(pdf) -> int:
    r = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True)
    m = re.search(r"Pages:\s+(\d+)", r.stdout)
    return int(m.group(1)) if m else 0


def main() -> str:
    g = Gate("O4.10", "Module 3: per-patient reports and audits", requires="O4.09")
    idx = pd.read_csv(common.OUT / "o4_02_patient_index.csv")
    prim = pd.read_csv(common.OUT / "o4_01_primary_set.csv").set_index("patient")
    pairs = pd.read_csv(common.OUT / "o4_03_split_night_pairs.csv").set_index("patient")
    mdc = json.loads((common.STATE / "O4_03.json").read_text())["results"]["linear"]["mdc95"]
    o2 = pd.read_parquet(common.upstream("objective2") / common.PROTOCOL["inputs"]["objective2"]["feature_matrix"])

    rows, problems = [], []
    for set_name in ("A_baseline", "B_followup_no_change", "C_followup_simulated_change"):
        d = OUTDIR / set_name
        d.mkdir(parents=True, exist_ok=True)
        files = []
        for x in build_inputs(set_name, idx, prim, pairs, mdc):
            fired = report.evaluate_rules(x)
            text, printed = report.render(x, fired)
            hits = report.forbidden_hits(text)
            untraced = audit_numbers(text, x, printed)
            (d / f"{x.patient}.md").write_text(text)
            (d / f"{x.patient}.json").write_text(json.dumps(dict(inputs=report.as_dict(x), printed=printed,
                                                                 fired=[r.__dict__ for r in fired]), indent=1))  # fmt: skip
            files.append(d / f"{x.patient}.md")
            if hits or untraced:
                problems.append(dict(set=set_name, patient=x.patient, forbidden=hits, untraced=untraced))
            rows.append(dict(set=set_name, patient=x.patient, **{r.rule: True for r in fired}))
        pdf = OUTDIR / f"{set_name}.pdf"
        ok = to_pdf(files, pdf)
        pages = pdf_pages(pdf) if ok else 0
        g.check(f"PDF for set {set_name} has one page per patient", ok and pages == len(files), f"{pages} pages", "review")

    fired = pd.DataFrame(rows).fillna(False)
    fired.to_csv(common.OUT / "o4_10_fired_rules.csv", index=False)
    dist = fired.drop(columns="patient").groupby("set").sum().astype(int)
    dist.to_csv(common.OUT / "o4_10_rule_distribution.csv")

    # Source check: report inputs equal the frozen sources
    a = idx.set_index("patient")
    src_ok = np.allclose(a.index_value, o2.loc[a.index, common.PROTOCOL["module1_monitoring"]["index"]])
    g.check(
        f"{3 * common.N_PRIMARY} reports written (3 sets x {common.N_PRIMARY})", len(fired) == 3 * common.N_PRIMARY, len(fired)
    )
    g.check("0 forbidden phrases in all reports", not any(p["forbidden"] for p in problems), problems[:3])
    g.check("every number in every report is traced", not any(p["untraced"] for p in problems), problems[:3])
    g.check("baseline index values equal the frozen O2 matrix", bool(src_ok))
    g.check("no report contains R0 for the 37 patients (all have >= 20 clean windows)", "R0_quality" not in fired.columns)
    mapping = (common.ROOT / "docs/submission/DECIDE_AI_mapping.md").read_text().splitlines()
    items = [ln.split("|")[1].strip() for ln in mapping if ln.startswith("| ") and not ln.startswith("| Item")]
    g.check("DECIDE-AI mapping covers all 38 checklist rows (17 AI-specific items with sub-items, 10 generic)",
            len(items) == 38 and len(set(items)) == 38, len(items))  # fmt: skip
    b = dist.loc["B_followup_no_change"]
    in_b = fired.set == "B_followup_no_change"
    b_changed = fired.loc[in_b & fired.get("R2_change", pd.Series(False, index=fired.index)).astype(bool), "patient"]
    g.results |= dict(rule_distribution=dist.to_dict(orient="index"), mdc95=mdc,
                      b_false_change_patients=b_changed.tolist(), b_r2_count=int(b.get("R2_change", 0)))  # fmt: skip
    return g.finish()


if __name__ == "__main__":
    main()
