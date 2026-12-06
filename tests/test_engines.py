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


def test_engine_registry_lists_both():
    engines = available_engines()
    assert set(engines) == {"composite", "fashn"}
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


def test_available_installs_the_shim_before_it_imports_fashn(monkeypatch):
    """The probe has to see the engine as usable on a machine with no parser.

    fashn_vton's pipeline module imports the NVIDIA-licensed parser at import
    time. Without the shim in place, `available()` reported "fashn-vton is not
    installed" on a GPU box where it was installed - which is exactly what
    happened on the first parser-free GPU run.
    """
    import sys
    import types

    from tryon_studio.engines import own_parser
    from tryon_studio.engines.fashn import FashnEngine

    seen: dict[str, object] = {}

    fake = types.ModuleType("fashn_vton")

    def _explode_on_import() -> None:
        seen["parser_module"] = sys.modules.get("fashn_human_parser")

    fake.__getattr__ = lambda name: _explode_on_import()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fashn_vton", fake)
    monkeypatch.delitem(sys.modules, "fashn_human_parser", raising=False)

    ok, reason = FashnEngine(weights_dir="weights").available()

    parser_module = seen.get("parser_module")
    assert parser_module is not None, reason
    assert getattr(parser_module, "FashnHumanParser", None) is own_parser.OwnPersonParser
