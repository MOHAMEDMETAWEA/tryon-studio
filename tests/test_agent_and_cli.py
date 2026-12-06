import json

from tryon_studio.agent import TryOnAgent
from tryon_studio.cli import main
from tryon_studio.contracts import Category, TryOnRequest


def _request(person, garment, **kwargs):
    return TryOnRequest(
        person=person, garment=garment, category=Category.TOPS, consent=True, **kwargs
    )


def test_agent_records_every_step(person, garment):
    report = TryOnAgent(engine_name="composite").run(_request(person, garment))
    names = [step.name for step in report.steps]
    assert names[0] == "analyse"
    assert "plan" in names
    assert any(name.startswith("attempt") for name in names)
    assert names[-1] == "report"
    assert report.images and report.engine == "composite"
    assert all(step.ok for step in report.steps)


def test_agent_report_is_json_ready(person, garment):
    report = TryOnAgent(engine_name="composite").run(_request(person, garment))
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["engine"] == "composite"
    assert payload["images"] == 1


def test_cli_writes_an_image(person_path, garment_path, tmp_path):
    out = tmp_path / "out"
    code = main(
        [
            "--person",
            str(person_path),
            "--garment",
            str(garment_path),
            "--category",
            "tops",
            "--consent",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert (out / "tryon_0.png").exists()


def test_cli_refuses_without_consent(person_path, garment_path, tmp_path, capsys):
    code = main(
        [
            "--person",
            str(person_path),
            "--garment",
            str(garment_path),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert code == 3
    assert "Consent" in capsys.readouterr().err


def test_report_carries_quality_diagnostics_and_a_best_candidate(person, garment):
    from tryon_studio.agent import TryOnAgent
    from tryon_studio.contracts import Category, GarmentPhotoType, TryOnRequest

    request = TryOnRequest(
        person=person,
        garment=garment,
        category=Category.TOPS,
        garment_photo_type=GarmentPhotoType.FLAT_LAY,
        consent=True,
        engine="composite",
    )
    report = TryOnAgent(engine_name="composite").run(request).to_dict()

    # Diagnostics are recorded per attempt, and the mechanical verifier is still
    # the only thing that decides whether an image is accepted.
    assert report["candidates"], "no quality diagnostics recorded"
    candidate = report["candidates"][0]
    assert candidate["mechanical_ok"] is True
    assert candidate["quality_score"] is not None
    assert "delta_e00" in candidate["quality_metrics"]
    assert report["best_candidate_attempt"] == 1


def test_quality_score_ranks_a_missing_region_last():
    from tryon_studio.agent import quality_score

    assert quality_score({"region_ok": False}) > 1000
    good = quality_score({"region_ok": True, "delta_e00": 2.0, "preserve_ssim": 0.95})
    bad = quality_score({"region_ok": True, "delta_e00": 18.0, "preserve_ssim": 0.55})
    assert good < bad
