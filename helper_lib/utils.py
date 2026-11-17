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


def save_weights(model, path):
    """Save only a model's weights (its state_dict), the safest format to load later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_diffusion(path, channels=(32, 64, 128, 128), device="cpu"):
    """Rebuild the diffusion UNet with the trained size and load its (EMA) weights."""
    from helper_lib.model import DiffusionModel  # Local import keeps load_gan's imports unchanged.

    model = DiffusionModel(channels=tuple(channels))
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def load_energy_model(path, width=32, device="cpu"):
    """Rebuild the energy model and load its weights."""
    from helper_lib.model import EnergyModel

    model = EnergyModel(width=width)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()
