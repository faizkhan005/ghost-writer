"""Spec: .kiro/specs/review-screen (API side). Runs the bundled demo page."""
import os

import pytest

os.environ.setdefault("GW_READER", "static")
os.environ.setdefault("GW_CHECKER", "off")

from fastapi.testclient import TestClient  # noqa: E402

from ghostwriter.api import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    assert client.get("/health").json()["ok"] is True


def test_demo_reads_and_fix_pins(client):
    page = client.post("/demo").json()
    assert len(page["lines"]) == 3
    first = page["lines"][0]
    assert first["words"][1]["word"] == "write"  # context beat the reader's "RAT"
    assert all(w["bbox"] for w in first["words"])

    # The user overrides word 1 with its second alternative; the line re-decodes.
    alt = first["words"][1]["alternatives"][1]["word"]
    req = {"line_index": 0, "pins": {"1": alt},
           "words": [{"candidates": w["candidates"], "bbox": w["bbox"],
                      "reader_guesses": w["reader_guesses"]} for w in first["words"]]}
    fixed = client.post("/fix", json=req).json()
    assert fixed["words"][1]["word"] == alt and fixed["words"][1]["pinned"]


def test_review_screen_is_served(client):
    """Component 1 is served by the API itself (React, no build step)."""
    page = client.get("/")
    assert page.status_code == 200 and '<div id="root">' in page.text
    js = client.get("/main.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert client.get("/components/WordPanel.js").status_code == 200


def test_bad_upload_is_400(client):
    r = client.post("/read", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400
