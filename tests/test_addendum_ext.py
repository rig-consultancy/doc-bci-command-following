"""Addendum A-EXT (Bath cohort, O4.13) is well formed and consistent with the frozen protocol.

No Bath data exist; only the addendum, the protocol, the M2 code constants and the Objective-2 addendum A2 file are read.
"""

from pathlib import Path

import pytest
import yaml

from src.o4 import common, mi

A = yaml.safe_load((common.ROOT / "config" / "addendum_A_EXT.yaml").read_text())
P = common.PROTOCOL


def test_status_and_step():
    assert A["status"] in {"DRAFT", "FROZEN"}
    assert A["step"] == "O4.13"
    assert (A["frozen_utc"] is None) == (A["status"] == "DRAFT")


def test_settings_match_protocol():
    for key in ("seed", "permutations", "bootstrap_resamples"):
        assert A["settings"][key] == P["settings"][key], key


def test_m2_pipeline_is_the_frozen_one():
    text = A["module2"]["pipeline"]
    assert "UNCHANGED" in text
    assert f"{mi.FS} Hz" in text and f"{mi.REJECT_UV:.0f} microvolt" in text
    assert f"{mi.EPOCH[0]}-{mi.EPOCH[1]} s" in text


def test_split_is_never_random():
    assert "never random" in A["module2"]["split"]


def test_stop_rules_match_protocol_alarms():
    rules = " ".join(A["stop_rules"])
    assert "10 %" in rules and "0.90" in rules


def test_a2_hash_matches_objective2_file():
    path = Path(A["module1"]["objective2_addendum"])
    if not path.exists():
        pytest.skip(f"Objective-2 addendum A2 not available: {path}")
    assert common.sha256(path) == A["module1"]["objective2_addendum_sha256"]
