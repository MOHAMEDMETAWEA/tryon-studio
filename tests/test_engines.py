import pytest

from tryon_studio.contracts import Category, TryOnRequest
from tryon_studio.engines.base import EngineUnavailable, available_engines, get_engine
from tryon_studio.pipeline import run_tryon, verify_result


def _request(person, garment, **kwargs):
    return TryOnRequest(
        person=person, garment=garment, category=Category.TOPS, consent=True, **kwargs
    )


def test_composite_runs_and_keeps_size(person, garment):
    result = run_tryon(_request(person, garment), engine_name="composite")
    assert result.engine == "composite"
    assert result.images[0].size == person.size
    assert result.elapsed_s >= 0


def test_composite_passes_verification(person, garment):
    request = _request(person, garment)
    result = run_tryon(request, engine_name="composite")
    check = verify_result(request, result)
    assert check.ok, check.failures
    assert check.metrics["torso_changed_fraction"] > 0.05


def test_verification_rejects_an_untouched_image(person, garment):
    from tryon_studio.contracts import TryOnResult

    request = _request(person, garment)
    untouched = TryOnResult(images=[person.copy()], engine="fake", elapsed_s=0.0)
    check = verify_result(request, untouched)
    assert not check.ok
    assert "garment_applied" in check.checks


def test_unknown_engine_is_refused():
    with pytest.raises(EngineUnavailable):
        get_engine("midjourney")


def test_engine_registry_lists_every_registered_engine():
    engines = available_engines()
    assert set(engines) == {"composite", "fashn", "idm-vton"}
    assert engines["composite"]["available"] is True


def test_fashn_reports_missing_weights_honestly():
    engines = available_engines()
    fashn = engines["fashn"]
    assert fashn["requires_gpu"] is True
    if not fashn["available"]:
        assert fashn["reason"]


def test_a_small_pasted_patch_is_not_a_tryon(person, garment):
    """The verifier must not bless an output where only a patch changed.

    Regression: a white shirt on a light tee produced a faint rectangle that the
    old share-only band accepted. A garment has to cover the torso.
    """
    from PIL import ImageDraw

    from tryon_studio.contracts import Category, TryOnRequest
    from tryon_studio.pipeline import verify_result

    class PatchEngine:
        name = "patch"
        requires_gpu = False

        def run(self, request):
            from tryon_studio.contracts import TryOnResult

            out = request.person.copy()
            box = (
                out.width // 2 - 30,
                int(out.height * 0.45),
                out.width // 2 + 30,
                int(out.height * 0.45) + 40,
            )
            ImageDraw.Draw(out).rectangle(box, fill=(30, 40, 160))
            return TryOnResult(images=[out], engine=self.name, elapsed_s=0.0, meta={})

    request = TryOnRequest(person=person, garment=garment, category=Category.TOPS, consent=True)
    result = PatchEngine().run(request)
    check = verify_result(request, result)
    assert not check.ok
    assert check.checks["garment_applied"] is False


def test_a_fixed_aspect_engine_is_measured_not_rejected(person, garment):
    """A 2:3 engine reframes a 3:4 person; that is a limit, not a broken frame."""
    from tryon_studio.contracts import Category, TryOnRequest, TryOnResult
    from tryon_studio.imageops import crop_to_aspect
    from tryon_studio.pipeline import verify_result

    class FixedAspectEngine:
        name = "fixed"
        requires_gpu = False

        def run(self, request):
            frame = crop_to_aspect(request.person, (576, 864)).resize((576, 864))
            return TryOnResult(images=[frame], engine=self.name, elapsed_s=0.0, meta={})

    request = TryOnRequest(person=person, garment=garment, category=Category.TOPS, consent=True)
    result = FixedAspectEngine().run(request)
    check = verify_result(request, result)
    assert check.checks["sane_size"] is True
    assert check.metrics["output_short_side"] == 576


def test_a_reframed_output_is_measured_not_failed(person, garment):
    """A fixed-size engine reframes the person; that is a metric, not a gate.

    Before this, `size_preserved` sat in the checks, so every quality-engine
    render came back not-ok while the failures list stayed empty.
    """
    from tryon_studio.contracts import TryOnResult

    request = _request(person, garment)
    result = run_tryon(request, engine_name="composite")
    reframed = result.images[0].resize((576, 768))

    check = verify_result(request, TryOnResult(images=[reframed], engine="fake", elapsed_s=0.0))

    assert check.metrics["size_preserved"] == 0.0
    assert "size_preserved" not in check.checks
    assert check.ok, check.failures
    assert check.failures == []


def test_the_fashn_engine_installs_our_parser_before_importing_fashn(monkeypatch, tmp_path):
    """The licence fix, proved at the seam: no NVIDIA parser can be loaded.

    ``fashn_vton.pipeline`` imports the parser package at import time and
    instantiates it in the pipeline constructor, so the shim has to be in place
    before the import. This test fakes ``fashn_vton`` and records what the
    constructor saw.
    """
    import sys
    import types

    from tryon_studio.engines import own_parser
    from tryon_studio.engines.fashn import FashnEngine

    seen: dict[str, object] = {}

    class FakePipeline:
        def __init__(self, weights_dir=None, device=None):
            seen["parser_module"] = sys.modules.get("fashn_human_parser")
            self.hp_model = None

    fake = types.ModuleType("fashn_vton")
    fake.TryOnPipeline = FakePipeline  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fashn_vton", fake)
    monkeypatch.delitem(sys.modules, "fashn_human_parser", raising=False)

    FashnEngine(weights_dir=str(tmp_path))._load()

    parser_module = seen["parser_module"]
    assert parser_module is not None
    assert getattr(parser_module, "FashnHumanParser", None) is own_parser.OwnPersonParser


def test_a_garment_that_covers_the_whole_torso_is_not_a_failure(person, garment):
    """A shirt covering the torso changes all of it. That used to fail.

    A 30-step FASHN render of a formal shirt came back with torso change 0.951 and
    was rejected by a 0.95 cap, while the render itself was fine. The cap now
    lives on the whole frame, where "the person is gone" actually shows up.
    """
    from tryon_studio.contracts import TryOnResult

    request = _request(person, garment)
    result = run_tryon(request, engine_name="composite")
    output = result.images[0]

    # Cover the torso region with the garment colour: change should be high there.
    from PIL import ImageDraw

    covered = output.copy()
    draw = ImageDraw.Draw(covered)
    draw.rectangle(
        [
            int(output.width * 0.25),
            int(output.height * 0.25),
            int(output.width * 0.75),
            int(output.height * 0.6),
        ],
        fill=(40, 70, 130),
    )
    check = verify_result(request, TryOnResult(images=[covered], engine="fake", elapsed_s=0.0))
    assert check.metrics["torso_changed_fraction"] > 0.0
    assert check.ok, check.failures


def test_a_destroyed_frame_is_still_rejected(person, garment):
    import numpy as np
    from PIL import Image

    from tryon_studio.contracts import TryOnResult

    request = _request(person, garment)
    rng = np.random.default_rng(3)
    noise = Image.fromarray(
        rng.integers(0, 256, size=(person.height, person.width, 3), dtype="uint8")
    )

    check = verify_result(request, TryOnResult(images=[noise], engine="fake", elapsed_s=0.0))

    assert not check.ok
    assert check.checks["frame_preserved"] is False
    assert any("whole frame" in failure for failure in check.failures)


def test_available_installs_the_shim_before_it_imports_fashn(monkeypatch, tmp_path):
    """The probe has to see the engine as usable on a machine with no parser.

    fashn_vton's pipeline module imports the NVIDIA-licensed parser at import
    time. Without the shim in place, `available()` reported "fashn-vton is not
    installed" on a GPU box where it was installed - which is exactly what
    happened on the first parser-free GPU run.
    """
    import sys

    from tryon_studio.engines import own_parser
    from tryon_studio.engines.fashn import FashnEngine

    monkeypatch.delitem(sys.modules, "fashn_human_parser", raising=False)

    ok, reason = FashnEngine(weights_dir=str(tmp_path / "absent")).available()

    assert ok is False  # fashn_vton is not installed on this box
    assert reason
    parser_module = sys.modules.get("fashn_human_parser")
    assert parser_module is not None, "available() imported fashn_vton without the shim"
    assert getattr(parser_module, "FashnHumanParser", None) is own_parser.OwnPersonParser


def test_face_check_is_unverified_when_the_source_has_no_detectable_face(person, garment):
    """A detector that finds no face has tested nothing: that is not a pass.

    This was the defect that let a render with a destroyed face through: the
    check reported True because faces_before was 0.
    """
    request = _request(person, garment)
    result = run_tryon(request, engine_name="composite")
    check = verify_result(request, result)
    assert check.metrics["faces_before"] == 0.0
    assert check.metrics["face_verified"] == 0.0
    assert "face_preserved" not in check.checks
    assert check.status == "unverified", check.status
    assert any("face_preserved" in note for note in check.unverified)


def test_face_check_fails_when_the_face_disappears(monkeypatch, person, garment):
    import tryon_studio.pipeline as pipeline

    seen = iter([[object()], []])

    def fake_detect(_image):
        return next(seen, [])

    monkeypatch.setattr(pipeline, "detect_faces", fake_detect)
    request = _request(person, garment)
    result = run_tryon(request, engine_name="composite")
    check = verify_result(request, result)
    assert check.checks["face_preserved"] is False
    assert check.status == "fail"
    assert any("face is no longer detectable" in f for f in check.failures)


def test_face_check_passes_when_the_face_survives(monkeypatch, person, garment):
    import tryon_studio.pipeline as pipeline

    monkeypatch.setattr(pipeline, "detect_faces", lambda _image: [object()])
    request = _request(person, garment)
    result = run_tryon(request, engine_name="composite")
    check = verify_result(request, result)
    assert check.checks["face_preserved"] is True
    assert check.status == "pass", (check.status, check.unverified, check.failures)


def test_face_check_is_unverified_when_the_detector_itself_is_missing(monkeypatch, person, garment):
    """An OpenCV build without a cascade returned [] and that read as a pass.

    That is the silent path this test closes: no detector is its own state,
    separate from "no face in this photo".
    """
    import tryon_studio.pipeline as pipeline

    monkeypatch.setattr(pipeline, "face_detector_available", lambda: False)
    request = _request(person, garment)
    result = run_tryon(request, engine_name="composite")
    check = verify_result(request, result)
    assert check.metrics["face_detector_available"] == 0.0
    assert check.status == "unverified", check.status
    assert any("no face cascade" in note for note in check.unverified)


def test_composite_refuses_a_frame_with_no_garment_in_it(person):
    """A flat frame is not a garment photograph, and the engine must say so.

    The frame here is a single colour with **zero** contrast: every pixel is
    (250, 250, 250), so there is no edge, no shape and nothing for any mask
    strategy to find. That is the case this test owns. It is deliberately not a
    near-invisible garment: a white shirt on a pale background is a photograph a
    customer really sends, and it must be dressed, not refused
    (`test_composite_dresses_a_white_shirt_on_a_pale_background`).
    """
    from PIL import Image

    from tryon_studio.engines.base import EngineFailed

    flat = Image.new("RGB", (600, 600), (250, 250, 250))
    with pytest.raises(EngineFailed) as caught:
        run_tryon(_request(person, flat), engine_name="composite")
    assert "could not be separated" in str(caught.value)


def test_composite_dresses_a_white_shirt_on_a_pale_background(person):
    """A white garment on a white background MUST be dressed, not refused.

    This is the input a shop actually sends: a white shirt photographed on a
    white card. The single border-colour strategy found 4.4% of the garment box
    and refused it; the fuller strategy set finds 74%. If someone narrows the
    cut-out back to one strategy, this test fails rather than quietly turning a
    real photograph into a refusal.
    """
    from PIL import Image, ImageDraw

    from tryon_studio.imageops import to_np

    white_on_pale = Image.new("RGB", (600, 600), (247, 247, 248))
    draw = ImageDraw.Draw(white_on_pale)
    draw.polygon(
        [(200, 120), (400, 120), (430, 180), (400, 460), (200, 460), (170, 180)],
        fill=(252, 252, 253),
    )
    request = _request(person, white_on_pale)
    result = run_tryon(request, engine_name="composite")
    check = verify_result(request, result)
    assert result.images, "the engine returned no image for a white garment on white"
    assert check.status != "fail", check.failures
    before = to_np(request.person.convert("RGB")).astype(float)
    after = to_np(result.images[0].convert("RGB")).astype(float)
    assert abs(after - before).mean() > 1.0, "the output is the input: nothing was dressed"


def test_composite_never_returns_the_input_unchanged(person, garment):
    from tryon_studio.engines.base import EngineFailed
    from tryon_studio.imageops import to_np

    request = _request(person, garment)
    try:
        result = run_tryon(request, engine_name="composite")
    except EngineFailed:
        return  # refusing is the correct alternative to a no-op result
    import numpy as np

    assert not np.array_equal(to_np(result.images[0]), to_np(person))


def test_composite_refuses_source_background_rectangle(person, monkeypatch):
    import numpy as np
    from PIL import Image, ImageDraw

    from tryon_studio.contracts import GarmentPhotoType
    from tryon_studio.engines import composite
    from tryon_studio.engines.base import EngineFailed
    from tryon_studio.preprocess import Box

    # An opaque mask framing a catalogue photo includes both backdrop edges.
    photo = Image.new("RGB", (128, 128), (245, 245, 245))
    ImageDraw.Draw(photo).ellipse((30, 30, 98, 98), fill=(208, 208, 208))
    mask = np.full((128, 128), 255, dtype=np.uint8)
    monkeypatch.setattr(composite, "garment_cutout", lambda _: (mask, Box(0, 0, 128, 128)))
    request = _request(person, photo, garment_photo_type=GarmentPhotoType.FLAT_LAY)
    with pytest.raises(EngineFailed, match="rectangle of source background"):
        composite.CompositeEngine().run(request)


def test_composite_checks_visible_destination_not_pose(monkeypatch, person, garment):
    import numpy as np

    from tryon_studio.engines import composite
    from tryon_studio.engines.base import EngineFailed
    from tryon_studio.preprocess import Box

    # Keep the source pose fixed. Move only the warp to a valid torso or over
    # the face and chin. Bypass face restoration to isolate the guard.
    monkeypatch.setattr(composite, "detect_faces", lambda _: [Box(210, 70, 92, 100)])
    monkeypatch.setattr(composite, "paste_face", lambda output, *_: output)
    monkeypatch.setattr(composite, "_upper_face", lambda *_: Box(210, 70, 92, 100))
    for top, bottom in ((240, 400), (100, 400)):
        warped = np.zeros((person.height, person.width, 4), dtype=np.uint8)
        warped[top:bottom, 210:302] = (235, 25, 40, 255)
        monkeypatch.setattr(composite, "warp_garment", lambda *_, result=warped: result)
        if top == 240:
            assert composite.CompositeEngine().run(_request(person, garment)).images
        else:
            with pytest.raises(EngineFailed, match="face or neck"):
                composite.CompositeEngine().run(_request(person, garment))


def test_composite_refuses_degenerate_output(person, garment, monkeypatch):
    import numpy as np

    from tryon_studio.engines import composite
    from tryon_studio.engines.base import EngineFailed

    warped = np.zeros((person.height, person.width, 4), dtype=np.uint8)
    warped[350:355, 240:250] = (235, 25, 40, 255)
    monkeypatch.setattr(composite, "warp_garment", lambda *_, result=warped: result)
    with pytest.raises(EngineFailed, match="plausible body region"):
        composite.CompositeEngine().run(_request(person, garment))
