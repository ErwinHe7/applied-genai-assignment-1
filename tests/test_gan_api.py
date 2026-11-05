"""Query the GAN endpoints with the real trained checkpoint."""

import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import torch

from app.gan import MODEL_DIR, MODEL_ID
from app.main import app
from helper_lib.generator import digit_grid, sample_digits
from helper_lib.utils import load_gan


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def png(content):
    image = Image.open(BytesIO(content))
    image.load()
    assert image.format == "PNG"
    return image


def test_generate_returns_a_png_grid(client):
    response = client.get("/gan/generate", params={"num_samples": 16, "seed": 42})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-gan-seed"] == "42"
    image = png(response.content)
    assert image.mode == "L"
    assert image.size == (488, 488)


def test_default_request_works_and_reports_its_seed(client):
    response = client.get("/gan/generate")
    assert response.status_code == 200
    seed = response.headers["x-gan-seed"]
    repeat = client.get("/gan/generate", params={"seed": seed})
    assert repeat.content == response.content


def test_seed_controls_the_output(client):
    first = client.get("/gan/generate", params={"seed": 1}).content
    assert first == client.get("/gan/generate", params={"seed": 1}).content
    assert first != client.get("/gan/generate", params={"seed": 2}).content


def test_api_output_matches_independent_checkpoint_inference(client):
    response = client.get("/gan/generate", params={"num_samples": 9, "seed": 123, "scale": 1})
    images = sample_digits(load_gan(MODEL_DIR / "mnist_gan.pt"), 9, seed=123)
    assert png(response.content).tobytes() == digit_grid(images).tobytes()


def test_json_endpoint_returns_each_digit(client):
    response = client.get("/gan/generate/json", params={"num_samples": 3, "seed": 42})
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == MODEL_ID
    assert data["seed"] == 42
    assert data["num_samples"] == 3
    assert data["image_shape"] == [1, 28, 28]
    assert len(data["digits_png_base64"]) == 3
    digits = [png(base64.b64decode(item)) for item in data["digits_png_base64"]]
    assert all(digit.size == (28, 28) and digit.mode == "L" for digit in digits)
    png(base64.b64decode(data["grid_png_base64"]))
    expected = sample_digits(load_gan(MODEL_DIR / "mnist_gan.pt"), 3, seed=42)
    actual = torch.tensor(list(digits[0].getdata()), dtype=torch.float32).view(28, 28) / 255
    assert torch.allclose(actual, expected[0, 0], atol=1 / 255)


@pytest.mark.parametrize("path", ["/gan/generate", "/gan/generate/json"])
@pytest.mark.parametrize("params", [
    {"num_samples": 0}, {"num_samples": 65}, {"num_samples": "many"},
    {"seed": -1}, {"seed": 2**32}, {"seed": "abc"},
])
def test_rejects_invalid_parameters(client, path, params):
    response = client.get(path, params=params)
    assert response.status_code == 422
    assert "detail" in response.json()


@pytest.mark.parametrize("scale", [0, 9])
def test_rejects_invalid_scale(client, scale):
    assert client.get("/gan/generate", params={"scale": scale}).status_code == 422


def test_accepts_boundary_values(client):
    assert client.get("/gan/generate", params={"num_samples": 1, "seed": 0}).status_code == 200
    assert client.get("/gan/generate", params={"num_samples": 64, "seed": 2**32 - 1}).status_code == 200


def test_model_metadata_and_discovery(client):
    data = client.get("/gan/model").json()
    assert data["model"] == MODEL_ID
    assert data["latent_dim"] == 100
    assert data["image_shape"] == [1, 28, 28]
    assert data["generator_parameters"] == 765761
    assert data["discriminator_parameters"] == 138817
    assert data["training"]["checkpoint_sha256"] == data["checkpoint_sha256"]
    assert client.get("/").json()["gan_metadata"] == "/gan/model"
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/gan/generate", "/gan/generate/json", "/gan/model"} <= set(paths)


def test_earlier_endpoints_still_work(client):
    assert client.get("/health").json() == {"status": "ok", "model": "en_core_web_md", "dimensions": 300}
    assert client.get("/embedding", params={"word": "apple"}).json()["dimensions"] == 300
    assert client.get("/cnn/model").status_code == 200
