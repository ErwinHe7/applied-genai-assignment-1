"""Load the trained Assignment 4 energy-based model once; sample and score images."""

import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from helper_lib.generator import ebm_sample, ebm_sample_from_chains
from helper_lib.model import CIFAR_SHAPE
from helper_lib.utils import load_energy_model, sha256_file

MODEL_ID = "assignment4-cifar10-ebm"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
DEFAULT_STEPS = {"chains": 60, "noise": 256}  # Chains: same as one training update. Noise: from scratch.

# Uploaded images are resized to CIFAR-10's 32 x 32 and scaled to [-1, 1], as in training.
ENERGY_TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
    transforms.ToTensor(),  # 0-255 -> 0-1, shape (3, 32, 32)
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # 0-1 -> -1 to 1
])


class ImageEBM:
    def __init__(self, model_dir: Path = MODEL_DIR):
        checkpoint = model_dir / "cifar10_ebm.pt"
        metadata = model_dir / "ebm_training_metrics.json"
        bank = model_dir / "ebm_chain_bank.pt"
        if not checkpoint.is_file() or not metadata.is_file() or not bank.is_file():
            raise RuntimeError(
                "Trained energy-model artifacts are missing. Include the submission's models/ folder "
                "or run python -m scripts.train_ebm and python -m scripts.evaluate_ebm."
            )
        self.metadata = json.loads(metadata.read_text(encoding="utf-8"))
        self.sha256 = sha256_file(checkpoint)
        if self.metadata.get("checkpoint_sha256") != self.sha256:
            raise RuntimeError("Energy-model checkpoint hash does not match its training metadata.")
        if self.metadata["chain_bank"]["sha256"] != sha256_file(bank):
            raise RuntimeError("Energy-model chain bank hash does not match its training metadata.")
        self.chain_bank = torch.load(bank, map_location="cpu", weights_only=True)  # uint8 (1024, 3, 32, 32)
        config = self.metadata["config"]
        self.model = load_energy_model(checkpoint, width=config["width"])
        if self.parameter_count() != config["parameters"]:
            raise RuntimeError("Energy-model checkpoint does not match the recorded architecture.")
        self.sampling = {name: config[key] for name, key in [
            ("step_size", "langevin_step_size"), ("noise_std", "langevin_noise_std"),
            ("grad_clip", "langevin_gradient_clip")]}

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters())

    def generate(self, num_samples: int, seed: int, steps: int, start: str = "chains"):
        """Langevin sampling; returns (num_samples, 3, 32, 32) in [0, 1].

        start="chains" continues stored training chains (the default, as in persistent
        training); start="noise" begins from uniform noise. Not wrapped in
        torch.inference_mode(): sampling needs dE/dx, the gradient with respect to the pixels.
        """
        if start == "chains":
            return ebm_sample_from_chains(self.model, self.chain_bank, num_samples, steps=steps,
                                          seed=seed, **self.sampling)
        if start == "noise":
            return ebm_sample(self.model, num_samples, steps=steps, seed=seed, **self.sampling)
        raise ValueError("start must be 'chains' or 'noise'.")

    def energy(self, image: Image.Image) -> float:
        """Energy of one RGB image, after resizing to 32 x 32 and scaling to [-1, 1]."""
        with torch.inference_mode():  # Scoring only needs E(x), not its gradient.
            return float(self.model(ENERGY_TRANSFORM(image).unsqueeze(0))[0])

    def describe(self) -> dict:
        return {
            "model": MODEL_ID,
            "image_shape": list(CIFAR_SHAPE),
            "sampler": ("Langevin dynamics. Default: continue one of 1,024 stored training chains for 60 "
                        "steps. Option: start from uniform noise (256 steps by default)."),
            "chain_bank_images": int(self.chain_bank.size(0)),
            "parameters": self.parameter_count(),
            "checkpoint_sha256": self.sha256,
            "training": self.metadata,
        }
