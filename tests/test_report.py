"""Module-3 rule engine: decision table, exclusivity, wording."""

import pytest

from src.o4 import report, step09_rules


def test_full_decision_table_matches_expectation():
    tab = step09_rules.decision_table()
    assert len(tab) == 36
    for row in tab.itertuples():
        assert set(row.fired.split(";")) == step09_rules.expected(row), row
        assert row.forbidden_hits == ""


def test_r0_excludes_everything_else():
    fired = report.evaluate_rules(step09_rules.case("poor", True, "beyond", "detected"))
    assert [r.rule for r in fired] == ["R0_quality"]


def test_change_is_direction_neutral():
    up = step09_rules.case("ok", False, "first", "not_assessed")
    up.previous_index, down = up.index_value - 0.03, None
    down = step09_rules.case("ok", False, "first", "not_assessed")
    down.previous_index = down.index_value + 0.03
    assert report.evaluate_rules(up)[0].message == report.evaluate_rules(down)[0].message


def test_boundary_change_equal_to_mdc_is_no_change():
    x = step09_rules.case("ok", False, "first", "not_assessed")
    x.previous_index = x.index_value - x.mdc95
    assert report.evaluate_rules(x)[0].rule == "R2b_no_change"


def test_messages_come_from_protocol():
    assert report.MESSAGES["R3b_cf_not_detected"].startswith("no command-following detected")


@pytest.mark.parametrize("text", ["patient is VS", "has improved", "start medication", "Recovery expected"])
def test_forbidden_detector(text):
    assert report.forbidden_hits(text)


def test_unknown_cf_status_rejected():
    x = step09_rules.case("ok", False, "first", "not_assessed")
    x.cf_status = "maybe"
    with pytest.raises(ValueError):
        report.evaluate_rules(x)


def test_every_printed_number_is_recorded():
    x = step09_rules.case("ok", True, "beyond", "not_detected")
    text, nums = report.render(x, report.evaluate_rules(x))
    for n in nums:
        assert n["printed"] in text


def test_number_audit_ignores_digits_inside_identifiers():
    from src.o4 import step10_reports as s10

    assert s10.NUM_RE.findall("patient P06 has 0.0548 at C3-C4, change +0.0010") == ["0.0548", "+0.0010"]
