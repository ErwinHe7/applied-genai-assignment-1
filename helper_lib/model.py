"""Model definitions: Assignment 3's GAN, and Assignment 4's diffusion and energy models."""

import math

import torch
from torch import nn
from torch.nn import functional as F

LATENT_DIM = 100  # Length of the random noise vector the generator starts from.
IMAGE_SHAPE = (1, 28, 28)  # MNIST: 1 grey channel, 28 pixels tall, 28 pixels wide.


class Generator(nn.Module):
    """Turn noise of shape (batch, 100) into images of shape (batch, 1, 28, 28)."""

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()  # Let PyTorch set up its parameter tracking.
        self.latent_dim = latent_dim  # Remember the expected noise length.
        # Fully connected layer: 100 inputs to 7 x 7 x 128 = 6,272 outputs.
        self.project = nn.Linear(latent_dim, 7 * 7 * 128)
        self.upsample = nn.Sequential(
            # Double the height and width: 128 channels of 7x7 to 64 channels of 14x14.
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),  # Rescale each channel to a steady mean and spread.
            nn.ReLU(),  # Keep positive values; set negative values to zero.
            # Double again: 64 channels of 14x14 to 1 channel of 28x28.
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),  # Squeeze every pixel into [-1, 1], matching real images.
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        if noise.ndim != 2 or noise.shape[1] != self.latent_dim:
            raise ValueError(f"Generator expects input shape (batch, {self.latent_dim}).")
        features = self.project(noise)  # (batch, 100) becomes (batch, 6272).
        grid = features.view(-1, 128, 7, 7)  # Reshape to (batch, 128, 7, 7).
        return self.upsample(grid)  # Finish at (batch, 1, 28, 28).


class Discriminator(nn.Module):
    """Score images of shape (batch, 1, 28, 28) as real or fake.

    forward() returns one raw score, called a logit, from the final Linear layer.
    sigmoid(logit) is the real/fake probability, available through probability().
    Training uses BCEWithLogitsLoss, which applies that sigmoid inside the loss
    because doing both steps together is numerically safer than BCELoss.
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Halve the height and width: 1 channel of 28x28 to 64 channels of 14x14.
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),  # Like ReLU, but negatives keep a slope of 0.2.
            # Halve again: 64 channels of 14x14 to 128 channels of 7x7.
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),  # Rescale each channel to a steady mean and spread.
            nn.LeakyReLU(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),  # (batch, 128, 7, 7) becomes (batch, 6272).
            nn.Linear(128 * 7 * 7, 1),  # Combine everything into one score per image.
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != IMAGE_SHAPE:
            raise ValueError("Discriminator expects input shape (batch, 1, 28, 28).")
        return self.classifier(self.features(images))

    def probability(self, images: torch.Tensor) -> torch.Tensor:
        """Return the probability, from 0 to 1, that each image is real."""
        return torch.sigmoid(self(images))


class GAN(nn.Module):
    """Hold the generator and discriminator so they save and move together."""

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.generator = Generator(latent_dim)
        self.discriminator = Discriminator()

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        return self.generator(noise)


def initialize_gan_weights(module: nn.Module) -> None:
    """Apply the DCGAN starting weights: small random values centered on zero."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, mean=1.0, std=0.02)
        nn.init.zeros_(module.bias)


def get_model(model_name: str) -> nn.Module:
    """Return a new, untrained model by name."""
    if model_name == "GAN":
        model = GAN()
        model.apply(initialize_gan_weights)  # Visit every layer and set its weights.
        return model
    if model_name == "CNN":
        from app.cnn import AssignmentCNN  # Assignment 2's CIFAR-10 classifier.
        return AssignmentCNN()
    if model_name == "Diffusion":
        return DiffusionModel()  # Assignment 4: denoising diffusion on CIFAR-10.
    if model_name == "EBM":
        return EnergyModel()  # Assignment 4: energy-based model on CIFAR-10.
    raise ValueError(f"Unknown model '{model_name}'. Available models: GAN, CNN, Diffusion, EBM.")


# ---------------------------------------------------------------------------
# Assignment 4, part 1: a denoising diffusion model for 32 x 32 colour images.
# ---------------------------------------------------------------------------

CIFAR_SHAPE = (3, 32, 32)  # CIFAR-10: 3 colour channels (red, green, blue), 32 x 32 pixels.
DIFFUSION_STEPS = 1000  # T: how many small noising steps turn an image into pure noise.


class SinusoidalTimeEmbedding(nn.Module):
    """Turn integer timesteps t into vectors of sines and cosines (Theory Questions 1-2).

    For an embedding of size d, with half = d / 2 and k = 0, 1, ..., half - 1:
        frequency_k = max_period ** (-k / half)
        embedding   = [sin(t * frequency_0), ..., sin(t * frequency_{half-1}),
                       cos(t * frequency_0), ..., cos(t * frequency_{half-1})]
    Fast-changing dimensions (frequency near 1) tell nearby timesteps apart; slow ones
    (frequency near 1 / max_period) change smoothly over the whole range of t.
    """

    def __init__(self, dim: int, max_period: float = 10000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("The embedding size must be even: half sines, half cosines.")
        self.dim = dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        k = torch.arange(half, dtype=torch.float32, device=timesteps.device)  # 0, 1, ..., half-1
        frequencies = torch.exp(-math.log(self.max_period) * k / half)  # max_period ** (-k / half)
        angles = timesteps.float()[:, None] * frequencies[None, :]  # (batch, half) table of t * frequency
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)  # (batch, dim)


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions that also receive the timestep, plus a shortcut connection.

    The time vector is projected to one number per channel and added to every pixel of
    that channel, so the same weights can behave differently at each noise level.
    """

    def __init__(self, in_channels: int, out_channels: int, time_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels)  # Normalise channel groups; batch-size independent.
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)  # Keeps H and W.
        self.time_projection = nn.Linear(time_dim, out_channels)  # Time vector -> one shift per channel.
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        # The shortcut needs a 1x1 convolution only when the channel count changes.
        self.shortcut = (nn.Conv2d(in_channels, out_channels, kernel_size=1)
                         if in_channels != out_channels else nn.Identity())

    def forward(self, x: torch.Tensor, time_vector: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))  # SiLU(x) = x * sigmoid(x), a smooth ReLU.
        h = h + self.time_projection(time_vector)[:, :, None, None]  # (B, C) -> (B, C, 1, 1), broadcast.
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.shortcut(x)  # Residual: the block learns a correction to its input.


class DiffusionUNet(nn.Module):
    """Predict the noise in a noisy image x_t, given x_t and its timestep t.

    Shapes for a batch of B images with the default channels (32, 64, 128, 128):
        input x_t (B, 3, 32, 32) -> 32x32 -> 16x16 -> 8x8 -> 4x4 bottleneck
        -> 8x8 -> 16x16 -> 32x32 -> predicted noise (B, 3, 32, 32)
    Three stride-2 convolutions halve the size three times (32 / 2**3 = 4). Each upward
    level is joined with the matching downward level by a skip connection.
    """

    def __init__(self, channels=(32, 64, 128, 128), embedding_dim: int = 64,
                 time_dim: int = 256) -> None:
        super().__init__()
        self.channels = tuple(channels)
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(embedding_dim),  # Fixed sines and cosines, no weights.
            nn.Linear(embedding_dim, time_dim),  # Learned mixing of those features.
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.stem = nn.Conv2d(CIFAR_SHAPE[0], channels[0], kernel_size=3, padding=1)  # 3 -> 32 channels.

        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        previous = channels[0]
        for level, width in enumerate(channels):
            self.down_blocks.append(ResidualBlock(previous, width, time_dim))
            if level < len(channels) - 1:  # No downsampling after the last (bottleneck) level.
                # kernel 4, stride 2, padding 1 maps size S to S / 2 exactly.
                self.downsamples.append(nn.Conv2d(width, width, kernel_size=4, stride=2, padding=1))
            previous = width

        self.middle = ResidualBlock(channels[-1], channels[-1], time_dim)  # Work at 4 x 4.

        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level in reversed(range(len(channels))):
            width = channels[level]
            # Input = current features joined (concatenated) with the saved skip features.
            self.up_blocks.append(ResidualBlock(previous + width, width, time_dim))
            if level > 0:
                self.upsamples.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),  # Double H and W.
                    nn.Conv2d(width, width, kernel_size=3, padding=1),  # Smooth the copied pixels.
                ))
            previous = width

        self.out_norm = nn.GroupNorm(8, channels[0])
        self.out_conv = nn.Conv2d(channels[0], CIFAR_SHAPE[0], kernel_size=3, padding=1)  # Back to 3 channels.
        nn.init.zeros_(self.out_conv.weight)  # Start by predicting zero noise; training is steadier.
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x_t: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if x_t.ndim != 4 or tuple(x_t.shape[1:]) != CIFAR_SHAPE:
            raise ValueError("DiffusionUNet expects images of shape (batch, 3, 32, 32).")
        time_vector = self.time_embedding(timesteps)  # (B, time_dim)
        h = self.stem(x_t)
        skips = []
        for level, block in enumerate(self.down_blocks):
            h = block(h, time_vector)
            skips.append(h)  # Remember the features at this resolution.
            if level < len(self.downsamples):
                h = self.downsamples[level](h)
        h = self.middle(h, time_vector)
        for index, block in enumerate(self.up_blocks):
            h = block(torch.cat([h, skips.pop()], dim=1), time_vector)  # Join along channels.
            if index < len(self.upsamples):
                h = self.upsamples[index](h)
        return self.out_conv(F.silu(self.out_norm(h)))  # Same shape as x_t.


class DiffusionModel(nn.Module):
    """The UNet together with the fixed DDPM noise schedule.

    betas[t] is the variance of the noise added at step t (linear from 1e-4 to 0.02).
    alpha_bars[t] = (1 - beta_0)(1 - beta_1)...(1 - beta_t) is how much of the original
    image survives after t + 1 steps, which lets us jump straight to any step:
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise
    The schedule is recomputed from these numbers, so checkpoints store only weights.
    """

    def __init__(self, timesteps: int = DIFFUSION_STEPS, beta_start: float = 1e-4,
                 beta_end: float = 0.02, channels=(32, 64, 128, 128)) -> None:
        super().__init__()
        self.timesteps = timesteps
        self.network = DiffusionUNet(channels=channels)
        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)
        alpha_bars = torch.cumprod(1.0 - betas, dim=0)  # Running product of (1 - beta).
        # Buffers move with .to(device) like weights, but are not trained or saved.
        self.register_buffer("betas", betas.float(), persistent=False)
        self.register_buffer("alpha_bars", alpha_bars.float(), persistent=False)

    def add_noise(self, x0: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward process: build x_t from a clean image x_0 in one step."""
        alpha_bar = self.alpha_bars[timesteps].view(-1, 1, 1, 1)  # One value per image, broadcast.
        return alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise

    def forward(self, x_t: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Return the network's estimate of the noise inside x_t."""
        return self.network(x_t, timesteps)

    @staticmethod
    def network_input_shape():
        return CIFAR_SHAPE


# ---------------------------------------------------------------------------
# Assignment 4, part 2: an energy-based model for 32 x 32 colour images.
# ---------------------------------------------------------------------------


class EnergyModel(nn.Module):
    """Give every image one number, its energy E(x). Low energy means "looks real".

    The model defines a probability through p(x) proportional to exp(-E(x)), but it never
    has to compute the normalising constant: training only compares energies of real and
    generated images, and sampling only needs the gradient of E with respect to x.

    SiLU (Swish) activations are smooth, so dE/dx changes smoothly too. There is no
    BatchNorm, because an image's energy must not depend on the other images in its batch.
    """

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, padding=1), nn.SiLU(),  # (B, 32, 32, 32)
            nn.Conv2d(width, 2 * width, kernel_size=4, stride=2, padding=1), nn.SiLU(),  # (B, 64, 16, 16)
            nn.Conv2d(2 * width, 4 * width, kernel_size=4, stride=2, padding=1), nn.SiLU(),  # (B, 128, 8, 8)
            nn.Conv2d(4 * width, 4 * width, kernel_size=4, stride=2, padding=1), nn.SiLU(),  # (B, 128, 4, 4)
        )
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),  # (B, 128 * 4 * 4) = (B, 2048)
            nn.Linear(4 * width * 4 * 4, 4 * width), nn.SiLU(),
            nn.Linear(4 * width, 1),  # One energy per image.
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != CIFAR_SHAPE:
            raise ValueError("EnergyModel expects images of shape (batch, 3, 32, 32).")
        return self.head(self.features(images)).squeeze(1)  # Shape (B,): one energy each.
