import pytest
from PIL import Image

from tryon_studio.contracts import Category, TryOnRequest
from tryon_studio.safety import SafetyError, check_request


def _request(person, garment, **kwargs):
    return TryOnRequest(person=person, garment=garment, category=Category.TOPS, **kwargs)


def test_consent_is_required(person, garment):
    with pytest.raises(SafetyError, match="Consent"):
        check_request(_request(person, garment, consent=False))


def test_consent_accepts_good_request(person, garment):
    assert check_request(_request(person, garment, consent=True)).ok


def test_tiny_images_rejected(person, garment):
    small = Image.new("RGB", (100, 100), "white")
    with pytest.raises(SafetyError, match="too small"):
        check_request(_request(small, garment, consent=True))


def test_category_aliases():
    assert Category.parse("dress") is Category.ONE_PIECES
    assert Category.parse("Tops") is Category.TOPS
    assert Category.parse("pants") is Category.BOTTOMS
    with pytest.raises(ValueError):
        Category.parse("hats")


def test_sample_and_step_bounds(person, garment):
    with pytest.raises(SafetyError):
        check_request(_request(person, garment, consent=True, num_samples=9))
    with pytest.raises(SafetyError):
        check_request(_request(person, garment, consent=True, steps=0))
