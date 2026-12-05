"""The runtime path must not touch the network.

This blocks sockets at the process level and runs the whole agent loop. If any
code below the API tries to open a connection, the test fails loudly.
"""

from __future__ import annotations

import socket

import pytest

from tryon_studio.agent import TryOnAgent
from tryon_studio.contracts import Category, TryOnRequest


@pytest.fixture
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted during inference")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    return blocked


def test_agent_runs_with_sockets_blocked(no_network, person, garment):
    request = TryOnRequest(person=person, garment=garment, category=Category.TOPS, consent=True)
    report = TryOnAgent(engine_name="composite").run(request)
    assert report.images, [step.detail for step in report.steps]
    assert all(step.ok for step in report.steps)
