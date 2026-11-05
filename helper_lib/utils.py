"""Save and load trained models."""

import hashlib
from pathlib import Path

import torch

from helper_lib.model import GAN


def save_gan(model, path):
    """Save both networks' weights to one file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "generator": model.generator.state_dict(),
        "discriminator": model.discriminator.state_dict(),
    }, path)


def load_gan(path, device="cpu"):
    """Rebuild the GAN and fill it with saved weights, ready for inference."""
    # weights_only=True refuses anything in the file except plain tensors and numbers.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = GAN()
    model.generator.load_state_dict(checkpoint["generator"])
    model.discriminator.load_state_dict(checkpoint["discriminator"])
    return model.to(device).eval()


def sha256_file(path):
    """Return a fingerprint of a file, used to confirm the checkpoint is unchanged."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
