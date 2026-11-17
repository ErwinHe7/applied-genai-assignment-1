"""Query the diffusion and energy-model endpoints with the real trained checkpoints."""

import base64
from io import BytesIO
import json
import shutil

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import torch

from app.diffusion import MODEL_DIR, MODEL_ID as DIFFUSION_ID, ImageDiffusion
from app.ebm import MODEL_ID as EBM_ID, ImageEBM
from app.main import app
from helper_lib.generator import diffusion_sample, ebm_sample, ebm_sample_from_chains, image_grid
from helper_lib.utils import load_diffusion, load_energy_model


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def png(content):
    image = Image.open(BytesIO(content))
    image.load()
    assert image.format == "PNG"
    return image


def upload(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return {"file": ("image.png", buffer.getvalue(), "image/png")}


@pytest.mark.parametrize("route", ["/diffusion/generate", "/ebm/generate"])
def test_generate_returns_an_rgb_png_grid(client, route):
    response = client.get(route, params={"num_samples": 4, "seed": 42, "steps": 10, "scale": 2})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    prefix = "x-diffusion" if route.startswith("/diffusion") else "x-ebm"
    assert response.headers[f"{prefix}-seed"] == "42"
    assert response.headers[f"{prefix}-steps"] == "10"
    image = png(response.content)
    assert image.mode == "RGB"
    assert image.size == (2 * (2 * 34 + 2), 2 * (2 * 34 + 2))  # 2 x 2 grid of 32px images, 2px borders.


@pytest.mark.parametrize("route", ["/diffusion/generate", "/ebm/generate"])
def test_seed_controls_the_output(client, route):
    params = {"num_samples": 2, "steps": 10}
    first = client.get(route, params={**params, "seed": 1}).content
    assert first == client.get(route, params={**params, "seed": 1}).content
    assert first != client.get(route, params={**params, "seed": 2}).content


def test_default_requests_report_their_seed(client):
    response = client.get("/diffusion/generate", params={"num_samples": 1, "steps": 10})
    seed = response.headers["x-diffusion-seed"]
    repeat = client.get("/diffusion/generate", params={"num_samples": 1, "steps": 10, "seed": seed})
    assert repeat.content == response.content


def test_diffusion_output_matches_independent_checkpoint_inference(client):
    response = client.get("/diffusion/generate", params={"num_samples": 4, "seed": 123, "steps": 20, "scale": 1})
    metadata = json.loads((MODEL_DIR / "diffusion_training_metrics.json").read_text(encoding="utf-8"))
    model = load_diffusion(MODEL_DIR / "cifar10_diffusion.pt", channels=metadata["config"]["unet_channels"])
    expected = image_grid(diffusion_sample(model, 4, steps=20, seed=123))
    assert png(response.content).tobytes() == expected.tobytes()


@pytest.mark.parametrize("start", ["chains", "noise"])
def test_ebm_output_matches_independent_checkpoint_inference(client, start):
    response = client.get("/ebm/generate", params={"num_samples": 4, "seed": 321, "steps": 20, "scale": 1,
                                                   "start": start})
    assert response.headers["x-ebm-start"] == start
    config = json.loads((MODEL_DIR / "ebm_training_metrics.json").read_text(encoding="utf-8"))["config"]
    model = load_energy_model(MODEL_DIR / "cifar10_ebm.pt", width=config["width"])
    settings = {"step_size": config["langevin_step_size"], "noise_std": config["langevin_noise_std"],
                "grad_clip": config["langevin_gradient_clip"]}
    if start == "chains":
        bank = torch.load(MODEL_DIR / "ebm_chain_bank.pt", weights_only=True)
        images = ebm_sample_from_chains(model, bank, 4, steps=20, seed=321, **settings)
    else:
        images = ebm_sample(model, 4, steps=20, seed=321, **settings)
    assert png(response.content).tobytes() == image_grid(images).tobytes()


@pytest.mark.parametrize("start, steps", [("chains", "60"), ("noise", "256")])
def test_ebm_default_steps_depend_on_the_start(client, start, steps):
    response = client.get("/ebm/generate", params={"num_samples": 1, "seed": 5, "start": start})
    assert response.status_code == 200
    assert (response.headers["x-ebm-start"], response.headers["x-ebm-steps"]) == (start, steps)
    assert client.get("/ebm/generate", params={"num_samples": 1, "seed": 5}).headers["x-ebm-start"] == "chains"


@pytest.mark.parametrize("route, model_id", [("/diffusion/generate/json", DIFFUSION_ID),
                                             ("/ebm/generate/json", EBM_ID)])
def test_json_endpoints_return_each_image(client, route, model_id):
    response = client.get(route, params={"num_samples": 3, "seed": 7, "steps": 10})
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == model_id
    assert (data["seed"], data["num_samples"], data["steps"]) == (7, 3, 10)
    assert data["start"] == ("chains" if route.startswith("/ebm") else None)
    assert data["image_shape"] == [3, 32, 32]
    assert len(data["images_png_base64"]) == 3
    for encoded in data["images_png_base64"]:
        image = png(base64.b64decode(encoded))
        assert (image.mode, image.size) == ("RGB", (32, 32))
    assert png(base64.b64decode(data["grid_png_base64"])).mode == "RGB"


@pytest.mark.parametrize("route, params", [
    ("/diffusion/generate", {"num_samples": 0}),
    ("/diffusion/generate", {"num_samples": 65}),
    ("/diffusion/generate", {"steps": 9}),
    ("/diffusion/generate", {"steps": 101}),
    ("/diffusion/generate", {"seed": -1}),
    ("/diffusion/generate", {"scale": 9}),
    ("/ebm/generate", {"steps": 513}),
    ("/ebm/generate", {"num_samples": "many"}),
    ("/ebm/generate", {"start": "image"}),
    ("/ebm/generate/json", {"seed": 2**32}),
])
def test_invalid_parameters_return_422(client, route, params):
    assert client.get(route, params=params).status_code == 422


def test_energy_endpoint_returns_a_score_and_references(client):
    metadata = json.loads((MODEL_DIR / "ebm_training_metrics.json").read_text(encoding="utf-8"))
    flat = Image.new("RGB", (64, 48), (120, 130, 140))
    response = client.post("/ebm/energy", files=upload(flat))
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == EBM_ID
    assert isinstance(data["energy"], float)
    assert data["reference_energies"] == metadata["evaluation"]["reference_energies"]


def test_energy_endpoint_rejects_bad_uploads(client):
    assert client.post("/ebm/energy", files={"file": ("bad.png", b"not an image", "image/png")}).status_code == 422
    assert client.post("/ebm/energy").status_code == 422


def test_metadata_and_index(client):
    for route, model_id in [("/diffusion/model", DIFFUSION_ID), ("/ebm/model", EBM_ID)]:
        data = client.get(route).json()
        assert data["model"] == model_id
        assert data["parameters"] == data["training"]["config"]["parameters"]
        assert len(data["checkpoint_sha256"]) == 64
    index = client.get("/").json()
    assert index["diffusion_generator"].startswith("/diffusion/generate")
    assert index["ebm_energy"] == "/ebm/energy"
    paths = client.get("/openapi.json").json()["paths"]
    for path in ["/diffusion/generate", "/diffusion/generate/json", "/diffusion/model",
                 "/ebm/generate", "/ebm/generate/json", "/ebm/energy", "/ebm/model"]:
        assert path in paths


@pytest.mark.parametrize("loader, weights, metadata", [
    (ImageDiffusion, "cifar10_diffusion.pt", "diffusion_training_metrics.json"),
    (ImageEBM, "cifar10_ebm.pt", "ebm_training_metrics.json"),
])
def test_rejects_checkpoints_that_do_not_match_metadata(tmp_path, loader, weights, metadata):
    shutil.copyfile(MODEL_DIR / weights, tmp_path / weights)
    shutil.copyfile(MODEL_DIR / metadata, tmp_path / metadata)
    shutil.copyfile(MODEL_DIR / "ebm_chain_bank.pt", tmp_path / "ebm_chain_bank.pt")
    loader(tmp_path)  # The untouched copy loads.
    with open(tmp_path / weights, "ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(RuntimeError, match="hash"):
        loader(tmp_path)
    (tmp_path / weights).unlink()
    with pytest.raises(RuntimeError, match="missing"):
        loader(tmp_path)


def test_rejects_a_modified_chain_bank(tmp_path):
    for name in ["cifar10_ebm.pt", "ebm_training_metrics.json", "ebm_chain_bank.pt"]:
        shutil.copyfile(MODEL_DIR / name, tmp_path / name)
    torch.save(torch.zeros(4, 3, 32, 32, dtype=torch.uint8), tmp_path / "ebm_chain_bank.pt")
    with pytest.raises(RuntimeError, match="chain bank"):
        ImageEBM(tmp_path)
