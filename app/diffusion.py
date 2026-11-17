"""Load the trained Assignment 4 diffusion model once and generate images on request."""

import json
from pathlib import Path

from helper_lib.generator import diffusion_sample
from helper_lib.model import CIFAR_SHAPE
from helper_lib.utils import load_diffusion, sha256_file

MODEL_ID = "assignment4-cifar10-diffusion"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


class ImageDiffusion:
    def __init__(self, model_dir: Path = MODEL_DIR):
        checkpoint = model_dir / "cifar10_diffusion.pt"
        metadata = model_dir / "diffusion_training_metrics.json"
        if not checkpoint.is_file() or not metadata.is_file():
            raise RuntimeError(
                "Trained diffusion artifacts are missing. Include the submission's models/ folder "
                "or run python -m scripts.train_diffusion and python -m scripts.evaluate_diffusion."
            )
        self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        self.sha256 = sha256_file(checkpoint)
        if self.metadata.get("checkpoint_sha256") != self.sha256:
            raise RuntimeError("Diffusion checkpoint hash does not match its training metadata.")
        config = self.metadata["config"]
        self.model = load_diffusion(checkpoint, channels=config["unet_channels"])
        if self.parameter_count() != config["parameters"]:
            raise RuntimeError("Diffusion checkpoint does not match the recorded architecture.")

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())

    def generate(self, num_samples: int, seed: int, steps: int):
        """Return images of shape (num_samples, 3, 32, 32) with pixels in [0, 1]."""
        return diffusion_sample(self.model, num_samples, steps=steps, seed=seed)

    def describe(self) -> dict:
        return {
            "model": MODEL_ID,
            "image_shape": list(CIFAR_SHAPE),
            "timesteps": self.model.timesteps,
            "sampler": "DDIM (eta = 0) over evenly spaced timesteps",
            "parameters": self.parameter_count(),
            "checkpoint_sha256": self.sha256,
            "training": self.metadata,
        }
