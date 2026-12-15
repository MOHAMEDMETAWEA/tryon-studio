"""Every page the API serves must exist in the deployment that serves it.

The sample bug was a path the code names and the deployment does not carry. The
pages have the same shape: /kiosk reads app/kiosk/catalog.json and /live reads
app/live.html with no check that either is there, and no test touched either
route. A missing file there is a 500 for a visitor and nothing red in CI.
"""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tryon_studio.api import app  # noqa: E402

client = TestClient(app)

MISSING_MARKER = "is missing from this deployment"


@pytest.mark.parametrize("path", ["/", "/kiosk", "/live"])
def test_the_page_is_in_the_deployment(path):
    response = client.get(path)
    assert response.status_code == 200, response.text
    assert MISSING_MARKER not in response.text


def test_the_kiosk_carries_its_catalog():
    """The route reads the catalog and injects it; a missing one is a 500."""
    response = client.get("/kiosk")
    assert response.status_code == 200, response.text
    assert "window.__CATALOG__ = {" in response.text
    assert '"items"' in response.text
