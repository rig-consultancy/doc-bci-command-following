"""Helpers of O4.01 (no real data)."""

import hashlib

import pytest

from src.o4 import step01_verify_inputs as s01


def test_edf_patient_id_handles_both_name_styles():
    assert s01.edf_patient_id("Patient 1_VS.edf") == "P01"
    assert s01.edf_patient_id("Patient_21_MCS+.edf") == "P21"
    with pytest.raises(ValueError):
        s01.edf_patient_id("Healthy_3.edf")


def test_has_channel_accepts_plain_and_referenced_labels():
    labels = ["EOG1", "C3:A2", "C4", "EDF Annotations"]
    assert s01.has_channel(labels, "C3") and s01.has_channel(labels, "C4")
    assert not s01.has_channel(labels, "O1")
    assert not s01.has_channel(["C34"], "C3")


def test_verify_checksum_list_detects_change_and_missing(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text("alpha")
    good = hashlib.sha256(b"alpha").hexdigest()
    (tmp_path / "SUMS").write_text(f"{good}  a.txt\n{good}  missing.txt\n")
    n, bad = s01.verify_checksum_list(tmp_path / "SUMS")
    assert n == 2 and bad == ["missing.txt"]
    a.write_text("changed")
    assert s01.verify_checksum_list(tmp_path / "SUMS")[1] == ["a.txt", "missing.txt"]


def test_edf_channel_labels_reads_only_the_label_block(tmp_path):
    head = b" " * 252 + b"2   "
    labels = b"C3:A2".ljust(16) + b"EDF Annotations".ljust(16)
    f = tmp_path / "x.edf"
    f.write_bytes(head + labels + b"\x00" * 100)
    assert s01.edf_channel_labels(f) == ["C3:A2", "EDF Annotations"]
