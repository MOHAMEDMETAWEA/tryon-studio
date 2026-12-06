"""The local runner: a report, a sentence for every failure, and no stack traces."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("local_run", ROOT / "scripts" / "local_run.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_run"] = module
    spec.loader.exec_module(module)
    return module


local_run = _load()


def test_doctor_reports_every_field_it_promises():
    report = local_run.capability_report()
    for key in (
        "python",
        "platform",
        "torch",
        "cuda_available",
        "device_name",
        "vram_gb",
        "driver",
        "cuda_runtime",
        "fashn_installed",
        "weights_present",
        "engines",
        "camera",
        "notes",
    ):
        assert key in report, key
    assert "composite" in report["engines"]
    assert report["camera"]["preview_fps"] > 0
    # The camera claim has to be conditional on hardware, never a flat "live".
    if not report["cuda_available"]:
        assert "not live" in report["camera"]["honest_label"]


def test_doctor_prints_without_a_gpu(capsys):
    assert local_run.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "what this machine can do" in out
    assert "camera path" in out


def test_selftest_runs_a_real_tryon_and_writes_a_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert local_run.main(["selftest"]) == 0
    out = capsys.readouterr().out
    assert "selftest ok" in out
    assert (tmp_path / "local-run-selftest.png").exists()


def test_a_missing_engine_is_a_sentence_not_a_traceback(capsys):
    code = local_run.main(
        [
            "tryon",
            "--person",
            str(ROOT / "examples" / "person_generated.png"),
            "--garment",
            str(ROOT / "examples" / "garment_flatlay_generated.png"),
            "--engine",
            "fashn",
            "--consent",
        ]
    )
    assert code == 1
    err = capsys.readouterr().out
    assert "not usable here" in err
    assert "doctor" in err


def test_a_missing_image_names_the_path(capsys):
    code = local_run.main(
        [
            "tryon",
            "--person",
            "definitely-not-here.png",
            "--garment",
            str(ROOT / "examples" / "garment_flatlay_generated.png"),
            "--consent",
        ]
    )
    assert code == 1
    assert "definitely-not-here.png" in capsys.readouterr().out


def test_the_camera_path_says_what_to_try_when_there_is_no_camera(capsys):
    pytest.importorskip("cv2")
    code = local_run.main(
        [
            "camera",
            "--garment",
            str(ROOT / "examples" / "garment_flatlay_generated.png"),
            "--probe",
            "--camera-index",
            "9",
        ]
    )
    assert code == 1
    assert "no camera at index 9" in capsys.readouterr().out
