"""Gate bookkeeping and integrity helpers."""

import hashlib
import json

import pytest

from src.o4 import common


def test_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"objective-4" * 1000)
    assert common.sha256(p) == hashlib.sha256(p.read_bytes()).hexdigest()


def test_protocol_frozen_or_gates_refuse():
    if common.PROTOCOL.get("status") == "FROZEN":
        common.assert_protocol_frozen()  # raises if the frozen protocol was edited without a deviation
    else:
        with pytest.raises(RuntimeError, match="not FROZEN"):
            common.Gate("O4.T", "must refuse while DRAFT")


def test_unapproved_gate_is_refused():
    with pytest.raises(RuntimeError, match="not been approved"):
        common.assert_approved("O4.99")


@pytest.mark.parametrize(
    ("checks", "expected"),
    [
        ([("a", True, "fail")], "PASS"),
        ([("a", True, "fail"), ("b", False, "review")], "REVIEW"),
        ([("a", False, "fail"), ("b", False, "review")], "FAIL"),
    ],
)
def test_gate_status_logic(tmp_path, monkeypatch, checks, expected):
    monkeypatch.setattr(common, "STATE", tmp_path)
    monkeypatch.setattr(common, "OUT", tmp_path)
    monkeypatch.setattr(common, "REVIEW", tmp_path)
    monkeypatch.setattr(common, "assert_protocol_frozen", lambda: None)
    g = common.Gate("O4.T", "test gate")
    for name, ok, sev in checks:
        g.check(name, ok, severity=sev)
    assert g.finish() == expected
    rec = json.loads((tmp_path / "O4_T.json").read_text())
    assert rec["status"] == expected and rec["decision"] == "awaiting human approval"
