"""Integration checks using the bundled trained checkpoint and independent logits."""

from io import BytesIO
import json
import math
import shutil

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.cnn import AssignmentCNN, CIFAR10_CLASSES
from app.classifier import ImageClassifier, MODEL_DIR
from app.main import app, MAX_IMAGE_BYTES
from app.preprocessing import inference_transform


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def image_bytes(mode="RGB", format="PNG", size=(32, 32)):
    image = Image.new(mode, size, color=127 if mode == "L" else (80, 140, 200))
    stream = BytesIO()
    image.save(stream, format=format)
    return stream.getvalue()


def test_prediction_matches_independent_checkpoint(client):
    content = image_bytes()
    response = client.post("/classify", files={"file": ("image.png", content, "image/png")})
    assert response.status_code == 200
    result = response.json()
    model = AssignmentCNN()
    model.load_state_dict(torch.load(MODEL_DIR / "cifar10_cnn.pt", map_location="cpu", weights_only=True))
    model.eval()
    with Image.open(BytesIO(content)) as image, torch.inference_mode():
        expected = torch.softmax(model(inference_transform()(image).unsqueeze(0)), dim=1)[0].numpy()
    actual = [result["probabilities"][name] for name in CIFAR10_CLASSES]
    np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=1e-6)
    class_id = int(expected.argmax())
    assert result["class_id"] == class_id
    assert result["class_name"] == CIFAR10_CLASSES[class_id]
    assert result["confidence"] == actual[class_id]
    assert math.isclose(sum(actual), 1.0, abs_tol=1e-6)


@pytest.mark.parametrize("mode,format", [("L", "PNG"), ("RGBA", "PNG"), ("RGB", "JPEG"), ("RGB", "WEBP"), ("RGB", "BMP")])
def test_image_modes_and_formats(client, mode, format):
    response = client.post("/classify", files={"file": ("sample", image_bytes(mode, format))})
    assert response.status_code == 200
    assert response.json()["class_name"] in CIFAR10_CLASSES


@pytest.mark.parametrize("content", [b"", b"not an image", b"\x89PNG\r\n\x1a\ntruncated"])
def test_corrupt_images(client, content):
    assert client.post("/classify", files={"file": ("bad.png", content)}).status_code == 422


def test_unsupported_format(client):
    assert client.post("/classify", files={"file": ("sample.gif", image_bytes(format="GIF"))}).status_code == 415


def test_large_upload(client):
    assert client.post("/classify", files={"file": ("large.png", b"x" * (MAX_IMAGE_BYTES + 1))}).status_code == 413


def test_large_decoded_image(client):
    assert client.post("/classify", files={"file": ("large.png", image_bytes(size=(2001, 2000)))}).status_code == 413


def test_missing_file(client):
    assert client.post("/classify").status_code == 422


def test_metadata_and_documentation(client):
    result = client.get("/cnn/model")
    assert result.status_code == 200
    metadata = result.json()
    assert metadata["input_shape"] == [3, 64, 64]
    assert metadata["parameter_count"] == 825398
    assert metadata["classes"] == list(CIFAR10_CLASSES)
    assert len(metadata["checkpoint_sha256"]) == 64
    assert metadata["training"]
    assert "/classify" in client.get("/openapi.json").json()["paths"]


def test_rejects_mismatched_checkpoint_metadata(tmp_path):
    shutil.copyfile(MODEL_DIR / "cifar10_cnn.pt", tmp_path / "cifar10_cnn.pt")
    metadata = json.loads((MODEL_DIR / "training_metrics.json").read_text())
    metadata["checkpoint_sha256"] = "0" * 64
    (tmp_path / "training_metrics.json").write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="checkpoint hash"):
        ImageClassifier(tmp_path)
