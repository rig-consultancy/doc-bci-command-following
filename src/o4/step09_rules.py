"""O4.09: Module 3 rule engine and decision-table verification.

Every combination of the four rule inputs is evaluated (quality ok/poor x model range crosses 0.5 yes/no x
change first/within/beyond MDC95 x command-following detected/not detected/not assessed = 36 cases). Required:
every rule fires in at least one case (100 % rule coverage), R0 excludes all other rules, exactly one rule per family
otherwise, messages are the frozen-protocol text, and no message or fixed text contains forbidden language.

Run:  PYTHONPATH=. .venv/bin/python -m src.o4.step09_rules
"""

from __future__ import annotations

import itertools

import pandas as pd

from src.o4 import common, report
from src.o4.common import Gate

FAMILIES = {"R1": {"R1_no_separation"}, "R2": {"R2_change", "R2b_no_change", "R2c_first"},
            "R3": {"R3_cf_detected", "R3b_cf_not_detected", "R3c_cf_not_assessed"}}  # fmt: skip


def case(quality: str, crosses: bool, change: str, cf: str) -> report.PatientInput:
    prev = {"first": None, "within": 0.050, "beyond": 0.020}[change]
    return report.PatientInput(
        patient="TEST", n_clean_windows=500 if quality == "ok" else 5, index_value=0.055, cohort_percentile=50.0,
        p_primary_mean=0.45, p_primary_low=0.30 if crosses else 0.10, p_primary_high=0.60 if crosses else 0.40,
        p_b1=0.40, mdc95=0.0248, previous_index=prev, cf_status=cf, cf_p=None if cf == "not_assessed" else 0.01,
    )  # fmt: skip


def decision_table() -> pd.DataFrame:
    rows = []
    for q, cr, ch, cf in itertools.product(["ok", "poor"], [True, False], ["first", "within", "beyond"],
                                           ["detected", "not_detected", "not_assessed"]):  # fmt: skip
        x = case(q, cr, ch, cf)
        fired = report.evaluate_rules(x)
        text, _ = report.render(x, fired)
        hits = ";".join(report.forbidden_hits(text))
        rows.append(dict(quality=q, range_crosses_05=cr, change=ch, command_following=cf,
                         fired=";".join(r.rule for r in fired), forbidden_hits=hits))  # fmt: skip
    return pd.DataFrame(rows)


def expected(row) -> set[str]:
    if row.quality == "poor":
        return {"R0_quality"}
    exp = {"R1_no_separation"} if row.range_crosses_05 else set()
    exp.add({"first": "R2c_first", "within": "R2b_no_change", "beyond": "R2_change"}[row.change])
    exp.add(
        {"detected": "R3_cf_detected", "not_detected": "R3b_cf_not_detected", "not_assessed": "R3c_cf_not_assessed"}[
            row.command_following
        ]
    )
    return exp


def main() -> str:
    g = Gate("O4.09", "Module 3: rule engine and decision-table tests", requires="O4.08")
    tab = decision_table()
    tab["expected"] = [";".join(sorted(expected(r))) for r in tab.itertuples()]
    tab["ok"] = [set(f.split(";")) == expected(r) for f, r in zip(tab.fired, tab.itertuples(), strict=True)]
    tab.to_csv(common.OUT / "o4_09_decision_table.csv", index=False)
    fired_all = set(";".join(tab.fired).split(";"))
    g.check("36 rule combinations evaluated", len(tab) == 36, len(tab))
    g.check("every combination fires exactly the expected rules", bool(tab.ok.all()), f"{int((~tab.ok).sum())} mismatches")
    g.check("100 % rule coverage (every rule fires at least once)", fired_all == set(report.MESSAGES),
            sorted(set(report.MESSAGES) - fired_all))  # fmt: skip
    g.check("rule messages are the frozen-protocol text", all(m in common.PROTOCOL["module3_report"]["rules"][k]
                                                               for k, m in report.MESSAGES.items()))  # fmt: skip
    g.check("no forbidden language in any rendered case", bool((tab.forbidden_hits == "").all()),
            tab.loc[tab.forbidden_hits != "", "forbidden_hits"].unique().tolist())  # fmt: skip
    g.check("forbidden-language detector catches planted phrases",
            report.forbidden_hits("The patient is MCS and improved; start therapy.") != [])  # fmt: skip
    g.results |= dict(n_cases=len(tab), rules_fired=sorted(fired_all), messages=report.MESSAGES)
    return g.finish()


if __name__ == "__main__":
    main()
