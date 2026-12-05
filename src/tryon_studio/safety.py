"""Input rules that keep the demo honest and out of trouble.

This is a content policy, not a classifier: it refuses categories the model is
not meant for, requires an explicit consent flag for every request, and refuses
inputs too small to judge. It never claims to detect a person's age.
"""

from __future__ import annotations

from dataclasses import dataclass

from .contracts import Category, TryOnRequest

MIN_SIDE = 256

BLOCKED_NOTE = (
    "This demo dresses a person in tops, bottoms and one-piece garments only. "
    "It does not accept underwear or swimwear, and it must not be used with "
    "images of anyone under 18 or without their consent."
)


class SafetyError(ValueError):
    """Raised when a request breaks a rule; the message is safe to show."""


@dataclass
class Check:
    ok: bool
    reason: str = ""


def check_request(request: TryOnRequest) -> Check:
    if not request.consent:
        raise SafetyError(
            "Consent is required: tick that the person in the photo agreed to this use."
        )
    if request.category not in (Category.TOPS, Category.BOTTOMS, Category.ONE_PIECES):
        raise SafetyError(BLOCKED_NOTE)
    for label, img in (("person", request.person), ("garment", request.garment)):
        if min(img.size) < MIN_SIDE:
            raise SafetyError(
                f"The {label} image is too small ({img.width}x{img.height}); "
                f"the shortest side must be at least {MIN_SIDE}px."
            )
    if request.num_samples < 1 or request.num_samples > 4:
        raise SafetyError("num_samples must be between 1 and 4.")
    if not 1 <= request.steps <= 100:
        raise SafetyError("steps must be between 1 and 100.")
    return Check(True)
