"""Tests for the web app with the real exported model."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from flowers import flower_web


@pytest.fixture(scope="module")
def client():
    """Test client; entering it loads the model."""
    with TestClient(flower_web.app) as test_client:
        yield test_client


def image_bytes(image_format="PNG", mode="RGB"):
    """A small image in the given format."""
    buffer = io.BytesIO()
    Image.new(mode, (40, 60)).save(buffer, image_format)
    return buffer.getvalue()


def test_page_and_health(client):
    assert "Which flower is this?" in client.get("/").text
    assert len(client.get("/health").json()["classes"]) == 5


@pytest.mark.parametrize("image_format, mode", [("PNG", "RGBA"), ("JPEG", "L"), ("WEBP", "RGB")])
def test_predict_accepts_common_images(client, image_format, mode):
    response = client.post("/predict", files={"file": ("f", image_bytes(image_format, mode))})
    body = response.json()
    assert response.status_code == 200
    assert body["label"] == body["all_classes"][0]["label"]
    assert sum(c["probability"] for c in body["all_classes"]) == pytest.approx(1, abs=0.01)


def test_predict_rejects_bad_uploads(client, monkeypatch):
    assert client.post("/predict", files={"file": ("f.jpg", b"no image")}).status_code == 422
    assert (
        client.post("/predict", files={"file": ("f.jpg", image_bytes("JPEG")[:200])}).status_code
        == 422
    )
    assert client.post("/predict").status_code == 422
    monkeypatch.setattr(flower_web, "MAX_UPLOAD_BYTES", 10)
    assert client.post("/predict", files={"file": ("f.png", image_bytes())}).status_code == 413
