"""Training loops: the GAN (Assignment 3), and diffusion and energy models (Assignment 4)."""

import torch
from torch.nn import functional as F

from helper_lib.generator import langevin_sample


def gan_train_step(model, real_images, criterion, optimizer, device="cpu"):
    """Update the discriminator once, then the generator once, on one batch."""
    generator, discriminator = model.generator, model.discriminator
    batch_size = real_images.size(0)  # Number of images in this batch.
    real_images = real_images.to(device)  # Move images to the CPU or GPU in use.
    real_labels = torch.ones(batch_size, 1, device=device)  # Target 1 means "real".
    fake_labels = torch.zeros(batch_size, 1, device=device)  # Target 0 means "fake".

    # --- Step 1: teach the discriminator to separate real from fake. ---
    noise = torch.randn(batch_size, generator.latent_dim, device=device)  # Random inputs.
    # detach() cuts the link to the generator, so this step leaves it unchanged.
    fake_images = generator(noise).detach()
    real_logits = discriminator(real_images)  # Scores for real images.
    fake_logits = discriminator(fake_images)  # Scores for fake images.
    # Binary cross-entropy is small when real scores high and fake scores low.
    d_loss = criterion(real_logits, real_labels) + criterion(fake_logits, fake_labels)
    optimizer["discriminator"].zero_grad()  # Clear gradients from the last update.
    d_loss.backward()  # Work out how each discriminator weight affected the loss.
    optimizer["discriminator"].step()  # Move those weights to lower the loss.

    # --- Step 2: teach the generator to fool the discriminator. ---
    noise = torch.randn(batch_size, generator.latent_dim, device=device)  # New inputs.
    fake_images = generator(noise)  # No detach: gradients must reach the generator.
    fake_logits = discriminator(fake_images)
    # Label the fakes "real": the loss is small when the discriminator is fooled.
    g_loss = criterion(fake_logits, real_labels)
    optimizer["generator"].zero_grad()
    g_loss.backward()  # Gradients flow through the discriminator into the generator.
    optimizer["generator"].step()  # Only generator weights change here.

    return {
        "d_loss": d_loss.item(),
        "g_loss": g_loss.item(),
        # Average probabilities: D(x) for real images and D(G(z)) for fakes.
        "d_real": torch.sigmoid(real_logits).mean().item(),
        "d_fake": torch.sigmoid(fake_logits).mean().item(),
    }


def train_gan(model, data_loader, criterion, optimizer, device="cpu", epochs=10, on_epoch_end=None):
    """Run the training loop and return the model.

    optimizer is a dictionary with "generator" and "discriminator" entries,
    because each network has its own weights to update. on_epoch_end, if given,
    receives (epoch_number, average_metrics) after every full pass over the data.
    """
    model.to(device)  # Put both networks on the chosen device.
    model.train()  # Training mode: BatchNorm uses and updates batch statistics.
    for epoch in range(1, epochs + 1):  # One epoch is one pass over all images.
        totals = {}  # Running sum of each metric for this epoch.
        for real_images, _labels in data_loader:  # An unconditional GAN ignores labels.
            metrics = gan_train_step(model, real_images, criterion, optimizer, device)
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value
        averages = {name: total / len(data_loader) for name, total in totals.items()}
        print(f"Epoch {epoch}/{epochs}: " + ", ".join(
            f"{name}={value:.4f}" for name, value in averages.items()), flush=True)
        if on_epoch_end is not None:
            on_epoch_end(epoch, averages)
    return model


# ---------------------------------------------------------------------------
# Diffusion model: learn to predict the noise that was added to an image.
# ---------------------------------------------------------------------------


def diffusion_train_step(model, clean_images, optimizer, max_grad_norm=1.0):
    """One DDPM update on a batch of clean images in [-1, 1]; returns the loss."""
    batch_size = clean_images.size(0)
    # 1. Pick a random timestep for every image, from 0 (barely noisy) to T-1 (pure noise).
    timesteps = torch.randint(0, model.timesteps, (batch_size,), device=clean_images.device)
    # 2. Draw the noise we will add. This is the "answer" the network must predict.
    noise = torch.randn_like(clean_images)
    # 3. Jump straight to step t: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise.
    noisy_images = model.add_noise(clean_images, timesteps, noise)
    # 4. The UNet sees only x_t and t, and guesses the noise.
    predicted_noise = model(noisy_images, timesteps)
    # 5. Loss: mean squared error between the guess and the real noise.
    loss = F.mse_loss(predicted_noise, noise)
    optimizer.zero_grad()  # Clear old gradients; PyTorch adds new ones on top otherwise.
    loss.backward()  # d(loss)/d(weight) for every UNet weight.
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)  # Cap rare huge updates.
    optimizer.step()  # Move each weight a little against its gradient.
    return loss.item()


@torch.no_grad()
def update_ema(ema_model, model, decay=0.999):
    """Keep a slowly moving average of the weights, which gives cleaner samples.

    ema = decay * ema + (1 - decay) * current, so each update moves the average 0.1%.
    """
    for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
        ema_parameter.mul_(decay).add_(parameter, alpha=1.0 - decay)


# ---------------------------------------------------------------------------
# Energy-based model: push real images' energy down and generated images' energy up.
# ---------------------------------------------------------------------------


class ReplayBuffer:
    """Store earlier Langevin samples so each training step can continue from them.

    Starting every chain from fresh noise would need hundreds of Langevin steps. Reusing
    old samples (Du & Mordatch, 2019) lets 60 steps per training update be enough. A
    small share of chains (5%) still restarts from noise, so the buffer keeps exploring.
    """

    def __init__(self, image_shape, max_size=8192, restart_probability=0.05, generator=None):
        self.max_size = max_size
        self.restart_probability = restart_probability
        self.generator = generator
        self.image_shape = tuple(image_shape)
        self.images = self._noise(128)  # Begin with uniform noise in [-1, 1].

    def _noise(self, count):
        return torch.rand((count, *self.image_shape), generator=self.generator) * 2 - 1

    def sample(self, batch_size):
        """Return starting points: about 95% old samples and 5% new noise."""
        restarts = int((torch.rand(batch_size, generator=self.generator) < self.restart_probability).sum())
        picks = torch.randint(0, self.images.size(0), (batch_size - restarts,), generator=self.generator)
        return torch.cat([self._noise(restarts), self.images[picks]], dim=0)

    def push(self, samples):
        """Add the newest samples at the front and forget the oldest past max_size."""
        self.images = torch.cat([samples.detach().cpu(), self.images], dim=0)[: self.max_size]


def ebm_train_step(model, real_images, buffer, optimizer, alpha=0.1, langevin_steps=60,
                   step_size=10.0, noise_std=0.005, grad_clip=0.03, generator=None):
    """One contrastive-divergence update of an energy model; returns the measurements.

    Two different gradients appear here, which is the point of this assignment:
      * Langevin sampling needs dE/dx: the gradient with respect to the input pixels,
        with the weights frozen (see langevin_sample in helper_lib/generator.py).
      * The weight update needs d(loss)/d(weights), with the samples treated as constants.
    """
    # Tiny noise on real images stops the model from relying on exact pixel values.
    real_images = (real_images + noise_std * torch.randn(real_images.shape, generator=generator)).clamp(-1, 1)
    # 1. Generate "fake" images: start from the buffer and walk downhill in energy.
    start = buffer.sample(real_images.size(0))
    fake_images = langevin_sample(model, start, steps=langevin_steps, step_size=step_size,
                                  noise_std=noise_std, grad_clip=grad_clip, generator=generator)
    buffer.push(fake_images)
    # 2. Score real and fake images together. fake_images was detached by langevin_sample,
    #    so gradients from this loss reach only the weights, never the sampling steps.
    energies = model(torch.cat([real_images, fake_images], dim=0))
    real_energy, fake_energy = energies.chunk(2, dim=0)  # First half real, second half fake.
    # 3. Contrastive divergence: lower real energy, raise fake energy.
    contrastive = real_energy.mean() - fake_energy.mean()
    # 4. Keep energies near zero; otherwise both could drift towards +/- infinity.
    regularization = alpha * (real_energy.pow(2).mean() + fake_energy.pow(2).mean())
    loss = contrastive + regularization
    optimizer.zero_grad()  # Without this, gradients would pile up across steps (Theory Q9).
    loss.backward()  # d(loss)/d(weight) for every energy-model weight.
    optimizer.step()
    return {
        "loss": loss.item(),
        "contrastive": contrastive.item(),
        "regularization": regularization.item(),
        "real_energy": real_energy.mean().item(),
        "fake_energy": fake_energy.mean().item(),
    }
