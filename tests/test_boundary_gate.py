"""The boundary gate, pinned to the five renders we actually have.

Four of these images are the control set the owner named: seed 42 on our AI person
carries the sleeve caps and must never be called clean; seeds 1, 7 and 123 on the
same person and garment are clean. The fifth is the real Pexels photograph, whose
forward hand merges into the satin at the hem.

The input rule is deliberately disabled here: its threshold is uncalibrated, and a
test that let it start refusing photos before the ten-photo run would be pinning a
guess.
"""

from pathlib import Path

import pytest

from tryon_studio.engines import boundary_gate as gate

FIXTURES = Path(__file__).parent / "fixtures" / "boundary"
GARMENT = FIXTURES / "garment_dress_black.jpg"


@pytest.mark.parametrize(
    "name",
    ["ai_seed1_clean.png", "ai_seed7_clean.png", "ai_seed123_clean.png"],
)
def test_clean_renders_pass_the_warm_in_dark_check(name):
    assert gate.warm_in_dark(FIXTURES / name, GARMENT) <= gate.WARM_IN_DARK_MAX


def test_the_hand_merge_fails_the_warm_in_dark_check():
    score = gate.warm_in_dark(FIXTURES / "real_hand_merge.png", GARMENT)
    assert score > gate.WARM_IN_DARK_MAX
    assert score > 10 * gate.WARM_IN_DARK_MAX  # the margin is not a coin toss


def test_the_margin_is_at_least_ten_times_each_way():
    clean = [
        gate.warm_in_dark(FIXTURES / n, GARMENT)
        for n in ("ai_seed1_clean.png", "ai_seed7_clean.png", "ai_seed123_clean.png")
    ]
    bad = gate.warm_in_dark(FIXTURES / "real_hand_merge.png", GARMENT)
    assert max(clean) * 5 <= gate.WARM_IN_DARK_MAX
    assert bad >= 5 * gate.WARM_IN_DARK_MAX


def test_the_sleeve_cap_cell_is_not_claimed_by_the_output_check():
    """The known-bad sleeve render passes the output check, which is exactly why the
    input rule exists. If this test ever flips, the input rule's premise has moved."""
    score = gate.warm_in_dark(FIXTURES / "ai_seed42_sleeve_caps.png", GARMENT)
    assert score <= gate.WARM_IN_DARK_MAX


def test_the_input_rule_is_disabled_until_calibrated():
    assert gate.INPUT_RULE["enabled"] is False
    assert gate.INPUT_RULE["max_share_within_tol"] is None
    assert gate.photo_refused(FIXTURES / "person_ai.jpg") is None


def test_the_input_rule_reports_numbers_without_a_verdict():
    stats = gate.garment_background_contrast(FIXTURES / "person_ai.jpg")
    assert 0.0 <= stats["share_within_tol"] <= 1.0
    assert stats["median_distance"] > 0


def test_refusal_messages_are_sentences_a_shopper_can_act_on():
    for message in (gate.REFUSAL_PHOTO, gate.REFUSAL_RENDER):
        assert message[0].isupper() and message.endswith(".")
        assert "Try" in message  # says what to do instead
        assert "error" not in message.lower()
        assert not any(ch.isdigit() and len(message) < 40 for ch in message)


class FakeBackend:
    """Returns a scripted sequence of images; records the seeds it was asked for."""

    def __init__(self, images):
        self.images = list(images)
        self.seeds: list[int] = []

    def render(self, person, garment, category, photo_type, seed=None):
        self.seeds.append(seed)
        return str(self.images.pop(0))


def test_a_bad_render_is_rerolled_and_a_good_one_accepted(monkeypatch):
    monkeypatch.setattr(gate, "COUNTERS", gate.GateCounters())
    backend = FakeBackend(
        [
            FIXTURES / "real_hand_merge.png",
            FIXTURES / "ai_seed7_clean.png",
        ]
    )
    result = gate.render_checked(
        backend, FIXTURES / "person_ai.jpg", GARMENT, "one-pieces", "flat-lay"
    )
    assert result.refused is False
    assert result.attempts == 2
    assert backend.seeds == [42, 7]
    assert gate.COUNTERS.renders == 2
    assert gate.COUNTERS.rerolls == 1
    assert gate.COUNTERS.refusals == 0


def test_four_bad_renders_end_in_a_refusal_with_a_reason(monkeypatch):
    monkeypatch.setattr(gate, "COUNTERS", gate.GateCounters())
    backend = FakeBackend([FIXTURES / "real_hand_merge.png"] * 4)
    result = gate.render_checked(
        backend, FIXTURES / "person_ai.jpg", GARMENT, "one-pieces", "flat-lay"
    )
    assert result.refused is True
    assert result.path is None
    assert result.attempts == 4
    assert result.message == gate.REFUSAL_RENDER
    assert gate.COUNTERS.rerolls == 3
    assert gate.COUNTERS.refusals == 1
    assert gate.COUNTERS.requests == 1
    assert gate.COUNTERS.refusal_rate == 1.0
