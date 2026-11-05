"""Model definitions. The GAN layers match Assignment 3's specification exactly."""

import torch
from torch import nn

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
    raise ValueError(f"Unknown model '{model_name}'. Available models: GAN, CNN.")
