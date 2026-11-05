"""Load the trained Assignment 3 GAN once and generate digits on request."""

import json
from pathlib import Path

from helper_lib.generator import sample_digits
from helper_lib.model import IMAGE_SHAPE, LATENT_DIM
from helper_lib.utils import load_gan, sha256_file

MODEL_ID = "assignment3-mnist-gan"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
GENERATOR_PARAMETERS = 765761
DISCRIMINATOR_PARAMETERS = 138817


class DigitGAN:
    def __init__(self, model_dir: Path = MODEL_DIR):
        checkpoint = model_dir / "mnist_gan.pt"
        metadata = model_dir / "gan_training_metrics.json"
        if not checkpoint.is_file() or not metadata.is_file():
            raise RuntimeError(
                "Trained GAN artifacts are missing. Include the submission's models/ folder "
                "or run python -m scripts.train_gan and python -m scripts.evaluate_gan."
            )
        self.model = load_gan(checkpoint)
        self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        self.sha256 = sha256_file(checkpoint)
        if self.metadata.get("checkpoint_sha256") != self.sha256:
            raise RuntimeError("GAN checkpoint hash does not match its training metadata.")
        if (self._count(self.model.generator) != GENERATOR_PARAMETERS
                or self._count(self.model.discriminator) != DISCRIMINATOR_PARAMETERS):
            raise RuntimeError("GAN checkpoint does not match the required architecture.")

    @staticmethod
    def _count(network) -> int:
        return sum(parameter.numel() for parameter in network.parameters())

    def generate(self, num_samples: int, seed: int):
        """Return images of shape (num_samples, 1, 28, 28) with pixels in [0, 1]."""
        return sample_digits(self.model, num_samples, seed=seed)

    def describe(self) -> dict:
        return {
            "model": MODEL_ID,
            "latent_dim": LATENT_DIM,
            "image_shape": list(IMAGE_SHAPE),
            "generator_parameters": self._count(self.model.generator),
            "discriminator_parameters": self._count(self.model.discriminator),
            "checkpoint_sha256": self.sha256,
            "training": self.metadata,
        }
