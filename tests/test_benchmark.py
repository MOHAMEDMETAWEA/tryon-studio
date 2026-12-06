"""The benchmark sweep: argument handling, append-not-overwrite, unique names."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _load_benchmark():
    spec = importlib.util.spec_from_file_location(
        "benchmark_script", ROOT / "scripts" / "benchmark.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_script"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_benchmark()


def test_cell_name_carries_every_sweep_dimension():
    name = bench._cell_name("t-shirt", 30, 1.5, 123, 0)
    assert name == "t-shirt_s30_g1.5_seed123"
    assert bench._cell_name("t-shirt", 30, 1.0, 123, 0) != name
    assert bench._cell_name("t-shirt", 20, 1.5, 123, 0) != name
    assert bench._cell_name("t-shirt", 30, 1.5, 42, 0) != name
    # A second sample of the same cell gets its own files, never overwriting.
    assert bench._cell_name("t-shirt", 30, 1.5, 123, 1) == "t-shirt_s30_g1.5_seed123_sample1"


def test_finite_round_turns_nan_into_null():
    assert bench._finite_round(float("nan")) is None
    assert bench._finite_round(float("inf")) is None
    assert bench._finite_round(1.23456) == 1.2346


def test_run_id_changes_with_the_configuration():
    class Args:
        engine = "fashn"
        steps = [20]
        guidance_scales = [1.5]
        seeds = [42]
        only = None

    first = bench._run_id(Args())
    Args.steps = [30]
    second = bench._run_id(Args())
    assert first.split("-")[-1] != second.split("-")[-1]


def test_results_are_appended_not_replaced(tmp_path):
    path = tmp_path / "results.json"
    bench._append_results(path, [{"pair": "a", "seconds": 1.0}])
    combined = bench._append_results(path, [{"pair": "b", "seconds": 2.0}])
    assert [row["pair"] for row in combined] == ["a", "b"]
    assert [row["pair"] for row in json.loads(path.read_text())] == ["a", "b"]


def test_a_corrupt_results_file_is_kept_aside(tmp_path):
    path = tmp_path / "results.json"
    path.write_text("{not json")
    combined = bench._append_results(path, [{"pair": "a"}])
    assert combined == [{"pair": "a"}]
    assert (tmp_path / "results.corrupt.json").read_text() == "{not json"


def test_a_sweep_writes_one_image_per_cell_and_appends_every_row(tmp_path, person, garment):
    pairs = tmp_path / "pairs.json"
    person_path = tmp_path / "person.png"
    garment_path = tmp_path / "garment.png"
    person.save(person_path)
    garment.save(garment_path)
    pairs.write_text(
        json.dumps(
            [
                {
                    "name": "tee",
                    "person": str(person_path),
                    "garment": str(garment_path),
                    "category": "tops",
                    "garment_shot": "flat-lay",
                }
            ]
        )
    )
    out = tmp_path / "bench"
    argv = [
        "benchmark.py",
        "--engine",
        "composite",
        "--pairs",
        str(pairs),
        "--out",
        str(out),
        "--steps",
        "1",
        "--guidance-scales",
        "1.0",
        "1.5",
        "--seeds",
        "7",
    ]
    monkeypatched = pytest.MonkeyPatch()
    monkeypatched.setattr(sys, "argv", argv)
    try:
        assert bench.main() == 0
    finally:
        monkeypatched.undo()

    rows = json.loads((out / "results.json").read_text())
    assert len(rows) == 2
    assert {row["guidance_scale"] for row in rows} == {1.0, 1.5}
    assert all(row["garment_shot"] == "flat-lay" for row in rows)
    run_dirs = [p for p in out.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    images = sorted(p.name for p in run_dirs[0].glob("*.png"))
    assert "tee_s1_g1_seed7.png" in images
    assert "tee_s1_g1.5_seed7.png" in images


def test_colour_delta_measures_the_changed_region_not_a_fixed_torso_box():
    """A correct navy tee scored 74.8 against a box that was half trousers.

    The changed mask must score a garment that landed correctly as correct,
    where the fixed torso box scores the same render as wrong. That gap is the
    whole reason the metric changed.
    """
    import cv2
    import numpy as np
    from PIL import Image

    red = (200, 40, 40)

    def person() -> np.ndarray:
        img = np.full((384, 288, 3), (200, 205, 210), np.uint8)
        cv2.circle(img, (144, 70), 38, (224, 172, 140), -1)  # head
        cv2.rectangle(img, (74, 110), (214, 240), (224, 172, 140), -1)  # bare torso
        cv2.rectangle(img, (74, 240), (214, 384), (30, 32, 40), -1)  # navy trousers
        rng = np.random.default_rng(0)
        noise = rng.integers(-6, 6, img.shape, dtype=np.int16)
        return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    before = person()
    after = before.copy()
    after[110:240, 74:214] = red  # the tee, and nothing else, changed

    tee_img = np.full((300, 300, 3), 245, np.uint8)
    cv2.rectangle(tee_img, (50, 50), (250, 250), red, -1)

    person_in, person_out = Image.fromarray(before), Image.fromarray(after)
    tee = Image.fromarray(tee_img)

    masked = bench.garment_colour_delta(person_out, tee, person_input=person_in)
    boxed = bench.garment_colour_delta(person_out, tee)

    # The fixed box reaches from the head to the hips, so it averages skin and
    # trousers into a tee that rendered perfectly.
    assert masked < 5.0, masked
    assert boxed > 15.0, boxed
    assert boxed > masked + 10.0, (boxed, masked)


def test_colour_delta_still_works_without_a_baseline_image():
    from PIL import Image

    from tests._synth import garment as synth_garment

    tee = Image.fromarray(synth_garment((28, 40, 92)))
    value = bench.garment_colour_delta(tee, tee)
    assert value == pytest.approx(0.0, abs=1.0)


def test_a_sweep_mirrors_each_image_as_it_lands(tmp_path, monkeypatch):
    """Save-first: a session that dies mid-sweep still leaves what it finished.

    The mirror is written per image, not at the end, because the end is exactly
    what a dead Colab session never reaches.
    """
    person_path = tmp_path / "person.png"
    garment_path = tmp_path / "garment.png"
    Image.new("RGB", (256, 384), (210, 210, 214)).save(person_path)
    garment_img = Image.new("RGB", (128, 128), (255, 255, 255))
    garment_img.paste((30, 40, 90), (20, 20, 108, 108))  # a garment it can separate
    garment_img.save(garment_path)
    pairs_path = tmp_path / "pairs.json"
    pairs_path.write_text(
        json.dumps(
            [
                {
                    "name": "tee",
                    "person": str(person_path),
                    "garment": str(garment_path),
                    "category": "tops",
                    "garment_shot": "flat-lay",
                }
            ]
        )
    )
    out = tmp_path / "bench"
    mirror = tmp_path / "mirror"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark.py",
            "--engine",
            "composite",
            "--pairs",
            str(pairs_path),
            "--out",
            str(out),
            "--steps",
            "1",
            "--guidance-scales",
            "1.0",
            "--seeds",
            "42",
            "--mirror-dir",
            str(mirror),
        ],
    )
    assert bench.main() == 0
    mirrored = sorted(p.name for p in mirror.glob("*.png"))
    assert any("_sheet" not in name for name in mirrored), mirrored
    assert (mirror / "results.json").exists()
