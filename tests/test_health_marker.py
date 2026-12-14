"""The health route says which build is running, not just that it is up."""

from fastapi.testclient import TestClient

from tryon_studio.api import app


def test_health_names_the_build_and_the_render_path():
    body = TestClient(app).get("/health").json()
    assert body["ok"] is True
    assert isinstance(body["pillow_patched"], bool)
    assert body["commit"]
    assert body["branch"]
    assert body["started_at"].endswith("Z")
    assert isinstance(body["real_render"], bool)


def test_commit_is_short_and_never_invented(monkeypatch):
    from tryon_studio import api

    monkeypatch.setenv("RENDER_GIT_COMMIT", "0123456789abcdef0123456789abcdef01234567")
    assert api._deployed_commit() == "0123456"
