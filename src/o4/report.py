"""Module 3: rule engine and per-patient report (protocol module3_report).

The rule messages are read verbatim from the frozen protocol, so the report can only say what was prespecified.
Rules are evaluated in order: R0 (quality; if it fires nothing else does), one of R1 (no separation), one of R2/R2b/R2c
(change), one of R3/R3b/R3c (command-following). Every fired rule is printed with its reason.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from src.o4 import common

P3 = common.PROTOCOL["module3_report"]
MIN_CLEAN_WINDOWS = 20  # Objective-1 rule D6 (clarification K2)
THERAPY_WORDS = ["medication", "dose", "therapy", "treat"]  # "treatment instructions" item of the forbidden list


def _message(rule_id: str) -> str:
    m = re.search(r"-> '([^']+)'", P3["rules"][rule_id])
    if not m:
        raise ValueError(f"no message in protocol rule {rule_id}")
    return m.group(1)


MESSAGES = {rid: _message(rid) for rid in P3["rules"]}
FORBIDDEN = [f for f in P3["forbidden_language"] if not f.startswith("treatment instructions")]


@dataclass
class PatientInput:
    patient: str
    n_clean_windows: int
    index_value: float
    cohort_percentile: float
    p_primary_mean: float
    p_primary_low: float
    p_primary_high: float
    p_b1: float
    mdc95: float
    previous_index: float | None = None
    cf_status: str = "not_assessed"  # detected | not_detected | not_assessed
    cf_p: float | None = None


@dataclass
class FiredRule:
    rule: str
    message: str
    reason: str


def evaluate_rules(x: PatientInput) -> list[FiredRule]:
    if x.n_clean_windows < MIN_CLEAN_WINDOWS:
        return [FiredRule("R0_quality", MESSAGES["R0_quality"], f"{x.n_clean_windows} clean C3-C4 windows < {MIN_CLEAN_WINDOWS}")]
    fired = []
    if x.p_primary_low <= 0.5 <= x.p_primary_high:
        fired.append(FiredRule("R1_no_separation", MESSAGES["R1_no_separation"],
                               f"model range {x.p_primary_low:.3f}-{x.p_primary_high:.3f} contains 0.500"))  # fmt: skip
    if x.previous_index is None:
        fired.append(FiredRule("R2c_first", MESSAGES["R2c_first"], "no previous recording"))
    else:
        change = x.index_value - x.previous_index
        rid = "R2_change" if abs(change) > x.mdc95 else "R2b_no_change"
        op = ">" if rid == "R2_change" else "<="
        fired.append(FiredRule(rid, MESSAGES[rid], f"|change| {abs(change):.4f} {op} MDC95 {x.mdc95:.4f}"))
    cf = {"detected": "R3_cf_detected", "not_detected": "R3b_cf_not_detected", "not_assessed": "R3c_cf_not_assessed"}
    if x.cf_status not in cf:
        raise ValueError(f"unknown command-following status {x.cf_status}")
    reason = "no motor-imagery recording" if x.cf_status == "not_assessed" else f"permutation p = {x.cf_p:.3f}"
    fired.append(FiredRule(cf[x.cf_status], MESSAGES[cf[x.cf_status]], reason))
    return fired


def render(x: PatientInput, fired: list[FiredRule]) -> tuple[str, list[dict]]:
    """Markdown report and the list of every number printed (value + field), for the number audit."""
    nums: list[dict] = []

    def n(field: str, value: float, fmt: str) -> str:
        s = format(value, fmt)
        nums.append(dict(field=field, printed=s, value=value))
        return s

    lines = [f"# EEG framework report: patient {x.patient}", "",
             "**Research use only; not a diagnosis.** Generated automatically from prespecified rules (Objective 4).", "",
             "## 1. EEG slowing index (Module 1)",
             f"- Relative alpha power, C3-C4, whole night: **{n('index_value', x.index_value, '.4f')}**",
             f"- Position in the research cohort (37 adults): percentile {n('cohort_percentile', x.cohort_percentile, '.0f')} "
             "(computed without diagnoses)",
             f"- Smallest real change between recordings (MDC95): {n('mdc95', x.mdc95, '.4f')}"]  # fmt: skip
    if x.previous_index is not None:
        lines.append(f"- Previous recording: {n('previous_index', x.previous_index, '.4f')}; "
                     f"change {n('change', x.index_value - x.previous_index, '+.4f')}")  # fmt: skip
    lines += ["", "## 2. Model outputs from Objective 3 (for information)",
              f"- Primary model, out-of-fold P(MCS): {n('p_primary_mean', x.p_primary_mean, '.3f')} "
              f"(range over repeats {n('p_primary_low', x.p_primary_low, '.3f')}-{n('p_primary_high', x.p_primary_high, '.3f')})",
              f"- Single-index baseline (B1), out-of-fold P(MCS): {n('p_b1', x.p_b1, '.3f')}",
              "- In the research cohort these probabilities did not reliably separate MCS from VS/UWS (Objective 3).",
              "", "## 3. Command-following test (Module 2)",
              f"- Status: {x.cf_status.replace('_', ' ')}", "", "## 4. Prespecified statements", ""]  # fmt: skip
    for r in fired:
        lines.append(f"- **{r.message}** ({r.rule}; reason: {r.reason})")
    lines += ["", "## 5. Limits (always printed)"] + [f"- {c}" for c in P3["always_printed"]] + [""]
    return "\n".join(lines), nums


def forbidden_hits(text: str) -> list[str]:
    low = text.lower()
    hits = [f for f in FORBIDDEN if re.search(rf"\b{re.escape(f.lower())}\b", low)]
    hits += [w for w in THERAPY_WORDS if re.search(rf"\b{w}", low)]
    return hits


def as_dict(x: PatientInput) -> dict:
    return asdict(x)
