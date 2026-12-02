"""The O4 protocol is well formed and consistent with the Objective-3 handover.

Only metadata is read here (YAML, file hashes, the handover column names); no patient-level value is analysed.
"""

import pandas as pd
import pytest

from src.o4 import common

P = common.PROTOCOL
SHA = "0123456789abcdef"


def _is_sha256(h: str) -> bool:
    return len(h) == 64 and all(c in SHA for c in h)


def test_required_sections_present():
    for key in (
        "objective_wording",
        "inputs",
        "module1_monitoring",
        "module2_command_following",
        "module3_report",
        "settings",
        "robustness",
        "steps",
        "claim_scope",
    ):
        assert key in P, key
    assert P["status"] in {"DRAFT", "FROZEN"}
    assert P["settings"]["seed"] == 20261020


def test_input_hashes_are_sha256():
    hashes = [
        v for obj in ("objective1", "objective2", "objective3") for k, v in P["inputs"][obj].items() if k.endswith("sha256")
    ]
    assert len(hashes) == 6 and all(_is_sha256(h) for h in hashes)


def test_steps_are_sequential():
    assert list(P["steps"]) == [f"O4.{i:02d}" for i in range(13)]


def test_every_wording_element_maps_to_steps_or_modules():
    trace = P["objective_wording"]["proposal_traceability"]
    assert set(trace) == {
        "interpretable",
        "BCI-oriented",
        "EEG biomarkers (O2)",
        "O3 predictive models",
        "support assessment",
        "rehabilitation decisions",
        "patients with DoC",
    }
    assert all(trace.values())


def test_diagnosis_is_never_an_allowed_claim():
    assert any("diagnosis" in c for c in P["claim_scope"]["not_allowed"])
    assert not any("diagnos" in c for c in P["claim_scope"]["allowed"])


def test_primary_montage_is_inside_secondary_doc_montage():
    m = P["module2_command_following"]["montages"]
    assert set(m["primary"]) <= set(m["secondary"])


def test_rules_cover_every_branch():
    rules = set(P["module3_report"]["rules"])
    assert {
        "R0_quality",
        "R1_no_separation",
        "R2_change",
        "R2b_no_change",
        "R2c_first",
        "R3_cf_detected",
        "R3b_cf_not_detected",
        "R3c_cf_not_assessed",
    } == rules


def test_index_column_is_in_o2_and_probabilities_in_o3_handover():
    """The index value comes from the O2 frozen matrix; the O3 handover supplies the probabilities (clarification K3)."""
    o2_dict = common.upstream("objective2") / "outputs/final/O2_data_dictionary.csv"
    handover = common.upstream("objective3") / P["inputs"]["objective3"]["handover"]
    if not (o2_dict.exists() and handover.exists()):
        pytest.skip("upstream metadata not available")
    assert P["module1_monitoring"]["index"] in set(pd.read_csv(o2_dict, keep_default_na=False)["column"])
    cols = set(pd.read_csv(handover, nrows=0).columns)
    assert {"p_mcs_oof_mean", "p_mcs_repeat_p2_5", "p_mcs_repeat_p97_5", "p_mcs_B1_oof"} <= cols
