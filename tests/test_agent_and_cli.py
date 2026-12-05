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
