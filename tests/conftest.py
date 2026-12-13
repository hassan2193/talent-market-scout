"""Shared fixtures: a network guard for every test, and a mocked Adzuna API for graph-level tests."""

import re
import socket

import httpx
import pytest

SEARCH_HOST = "api.adzuna.com"
SEARCH_PATH_PATTERN = r"^/v1/api/jobs/[a-z]{2}/search/\d+$"
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def _block_real_network(monkeypatch):
    """Fail loudly if any test tries to reach a real host. (respx mocks never reach a socket.)"""
    real_connect = socket.socket.connect

    def guarded(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else address
        if host not in LOOPBACK:
            raise RuntimeError(f"real network access is blocked in tests (tried to reach {host!r})")
        return real_connect(self, address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def echo_adzuna(request: httpx.Request) -> httpx.Response:
    """A fake Adzuna that answers any search with 3 postings titled after the query."""
    what = request.url.params.get("what", "")
    page = request.url.path.rsplit("/", 1)[-1]
    where = request.url.params.get("where", "")
    titles = [what, f"Senior {what}", f"{what} Specialist"]
    results = [
        {
            "id": f"{_slug(what)}-{page}-{i}",
            "title": title,
            "description": f"A {title} role.",
            "created": "2026-12-10T09:00:00Z",
            "redirect_url": f"https://www.adzuna.example/jobs/land/ad/{_slug(what)}-{page}-{i}",
            "company": {"display_name": f"Employer {i}"},
            "location": {"display_name": where or "Anywhere"},
        }
        for i, title in enumerate(titles)
    ]
    return httpx.Response(200, json={"count": 100, "results": results})


@pytest.fixture
def adzuna_echo(respx_mock):
    """Route every Adzuna search to ``echo_adzuna``. Tests can replace ``route.side_effect``."""
    return respx_mock.get(host=SEARCH_HOST, path__regex=SEARCH_PATH_PATTERN).mock(side_effect=echo_adzuna)
