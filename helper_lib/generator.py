"""Turn a trained generator into viewable images."""

import math

import torch
from PIL import Image
from torchvision.utils import make_grid


def sample_digits(model, num_samples, device="cpu", seed=None):
    """Return generated images of shape (num_samples, 1, 28, 28) with pixels in [0, 1]."""
    generator = getattr(model, "generator", model)  # Accept a GAN or a bare Generator.
    was_training = generator.training  # Remember the mode so it can be restored.
    generator.eval()  # Evaluation mode: BatchNorm uses its stored statistics.
    random_source = torch.Generator(device=device)  # A private random number stream.
    if seed is None:
        random_source.seed()  # No seed given: start from fresh randomness.
    else:
        random_source.manual_seed(seed)  # Same seed, same noise, same digits.
    noise = torch.randn(num_samples, generator.latent_dim, device=device, generator=random_source)
    with torch.inference_mode():  # Skip gradient tracking; it is unnecessary here.
        images = generator(noise)  # Pixels come out in [-1, 1] from Tanh.
    generator.train(was_training)
    return ((images + 1) / 2).clamp(0, 1).cpu()  # Convert [-1, 1] to [0, 1].


def digit_grid(images, scale=1):
    """Arrange images in a near-square grid and return a greyscale PIL image."""
    columns = math.ceil(math.sqrt(images.size(0)))  # 16 images make a 4-wide grid.
    grid = make_grid(images, nrow=columns, padding=2, pad_value=0.25)  # Shape (3, H, W).
    pixels = grid[0].mul(255).round().byte().numpy()  # Keep one channel; use 0-255.
    picture = Image.fromarray(pixels, mode="L")  # "L" means 8-bit greyscale.
    if scale > 1:  # NEAREST enlarges pixels as sharp squares rather than blurring them.
        picture = picture.resize((picture.width * scale, picture.height * scale), Image.NEAREST)
    return picture


def generate_samples(model, device, num_samples=10):
    """Generate num_samples digits from random noise and plot them on a grid."""
    import matplotlib.pyplot as plt  # Imported here because the API server never plots.

    plt.imshow(digit_grid(sample_digits(model, num_samples, device)), cmap="gray")
    plt.axis("off")
    plt.show()
