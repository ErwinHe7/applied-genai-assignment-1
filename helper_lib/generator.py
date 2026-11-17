"""Sample from trained models (GAN, diffusion, energy) and turn the results into images."""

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


def random_source(seed=None, device="cpu"):
    """A private random number stream: the same seed always gives the same numbers."""
    source = torch.Generator(device=device)
    if seed is None:
        source.seed()  # Fresh, unpredictable randomness.
    else:
        source.manual_seed(seed)
    return source


def image_grid(images, scale=1, padding=2):
    """Arrange RGB images in [0, 1] of shape (N, 3, H, W) in a near-square grid."""
    columns = math.ceil(math.sqrt(images.size(0)))
    grid = make_grid(images, nrow=columns, padding=padding, pad_value=1.0)  # White borders.
    pixels = grid.mul(255).round().byte().permute(1, 2, 0).numpy()  # (H, W, 3) bytes for PIL.
    picture = Image.fromarray(pixels, mode="RGB")
    if scale > 1:  # NEAREST keeps each pixel a sharp square instead of blurring it.
        picture = picture.resize((picture.width * scale, picture.height * scale), Image.NEAREST)
    return picture


def to_unit_range(images):
    """Convert model outputs in [-1, 1] to displayable pixels in [0, 1]."""
    return ((images + 1) / 2).clamp(0, 1)


# ---------------------------------------------------------------------------
# Diffusion: start from pure noise and remove a little of it at a time.
# ---------------------------------------------------------------------------


def diffusion_timesteps(total_steps, sampling_steps):
    """Evenly spaced timesteps from T-1 down to 0, e.g. 999, 979, ..., 0 for 50 steps."""
    if not 1 <= sampling_steps <= total_steps:
        raise ValueError(f"sampling_steps must be between 1 and {total_steps}.")
    return torch.linspace(total_steps - 1, 0, sampling_steps).round().long()


def diffusion_sample(model, num_samples, steps=50, seed=None, eta=0.0, device="cpu"):
    """Generate images with DDIM (Song et al., 2021); returns (N, 3, 32, 32) in [0, 1].

    DDIM skips most of the 1,000 training timesteps, so 50 network calls are enough.
    With steps=1000 and eta=1 the update is the original DDPM sampler (Ho et al., 2020).
    At each visited timestep t, followed by an earlier timestep s:
        noise_hat = UNet(x_t, t)
        x0_hat    = (x_t - sqrt(1 - abar_t) * noise_hat) / sqrt(abar_t)      # Guess the clean image.
        x_s       = sqrt(abar_s) * x0_hat + sqrt(1 - abar_s - sigma^2) * noise_hat + sigma * z
    """
    network_was_training = model.training
    model.eval()  # Evaluation mode; this UNet has no dropout, but keep the convention.
    source = random_source(seed, device)
    x = torch.randn((num_samples, *model.network_input_shape()), generator=source, device=device)
    times = diffusion_timesteps(model.timesteps, steps).to(device)
    with torch.inference_mode():  # Sampling needs no gradients at all.
        for index, t in enumerate(times):
            abar_t = model.alpha_bars[t]
            abar_s = model.alpha_bars[times[index + 1]] if index + 1 < len(times) else torch.tensor(1.0, device=device)
            predicted_noise = model(x, t.repeat(num_samples))  # Same t for every image.
            x0_hat = ((x - (1 - abar_t).sqrt() * predicted_noise) / abar_t.sqrt()).clamp(-1, 1)
            # Recompute the noise that matches the clipped clean-image guess.
            predicted_noise = (x - abar_t.sqrt() * x0_hat) / (1 - abar_t).sqrt()
            # sigma = 0 (eta = 0) makes sampling deterministic for a given starting noise.
            sigma = eta * ((1 - abar_s) / (1 - abar_t) * (1 - abar_t / abar_s)).clamp(min=0).sqrt()
            fresh = torch.randn(x.shape, generator=source, device=device) if eta > 0 else 0.0
            x = (abar_s.sqrt() * x0_hat
                 + (1 - abar_s - sigma ** 2).clamp(min=0).sqrt() * predicted_noise
                 + sigma * fresh)
    model.train(network_was_training)
    return to_unit_range(x).cpu()


# ---------------------------------------------------------------------------
# Energy-based model: gradient descent on the IMAGE, not on the weights.
# ---------------------------------------------------------------------------


def langevin_sample(energy_model, start, steps=60, step_size=10.0, noise_std=0.005,
                    grad_clip=0.03, generator=None):
    """Lower the energy of the images in `start` with Langevin dynamics; returns [-1, 1].

    Each step:  x <- x + noise,  then  x <- x - step_size * clip(dE/dx).
    Ordinary training changes weights to lower a loss. Here the weights stay fixed and
    the pixels change to lower the energy, so we must ask PyTorch for gradients with
    respect to the INPUT x and switch them off for the parameters.
    """
    was_training = energy_model.training
    energy_model.eval()
    # Freeze the weights: requires_grad=False means autograd will not track them.
    previous_flags = [parameter.requires_grad for parameter in energy_model.parameters()]
    for parameter in energy_model.parameters():
        parameter.requires_grad_(False)
    x = start.detach().clone()  # A fresh leaf tensor that is not linked to any earlier graph.
    try:
        with torch.enable_grad():  # Gradients are needed even if the caller turned them off.
            for _ in range(steps):
                noise = torch.randn(x.shape, generator=generator, device=x.device)
                x = (x + noise_std * noise).clamp(-1, 1)  # Small random kick keeps chains exploring.
                x.requires_grad_(True)  # Track how the energy depends on every pixel.
                energy = energy_model(x).sum()  # Sum: each image's gradient involves only its own energy.
                (gradient,) = torch.autograd.grad(energy, x)  # dE/dx, same shape as x.
                # Step downhill. detach() ends this step's graph so memory does not grow.
                x = (x - step_size * gradient.clamp(-grad_clip, grad_clip)).detach().clamp(-1, 1)
    finally:  # Restore the model exactly as it was, even if something failed.
        for parameter, flag in zip(energy_model.parameters(), previous_flags):
            parameter.requires_grad_(flag)
        energy_model.train(was_training)
    return x


def ebm_sample(energy_model, num_samples, steps=256, seed=None, step_size=10.0,
               noise_std=0.005, grad_clip=0.03, device="cpu"):
    """Generate images from uniform noise with Langevin dynamics; returns [0, 1]."""
    source = random_source(seed, device)
    start = torch.rand((num_samples, 3, 32, 32), generator=source, device=device) * 2 - 1
    images = langevin_sample(energy_model, start, steps=steps, step_size=step_size,
                             noise_std=noise_std, grad_clip=grad_clip, generator=source)
    return to_unit_range(images).cpu()


def ebm_sample_from_chains(energy_model, chain_bank, num_samples, steps=60, seed=None,
                           step_size=10.0, noise_std=0.005, grad_clip=0.03, device="cpu"):
    """Continue stored Langevin chains (persistent sampling); returns [0, 1].

    chain_bank holds uint8 images (N, 3, 32, 32) saved from the training replay buffer:
    the chains that training had already run for many steps. The seed picks which
    chains to continue, then `steps` more Langevin steps are applied, as in training.
    """
    source = random_source(seed, device)
    picks = torch.randint(0, chain_bank.size(0), (num_samples,), generator=source, device=device)
    start = chain_bank[picks].to(device).float().div(127.5).sub(1.0)  # uint8 -> [-1, 1]
    images = langevin_sample(energy_model, start, steps=steps, step_size=step_size,
                             noise_std=noise_std, grad_clip=grad_clip, generator=source)
    return to_unit_range(images).cpu()
