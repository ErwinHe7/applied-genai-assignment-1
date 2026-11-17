"""Load MNIST for the GAN and CIFAR-10 for the diffusion and energy models."""

import numpy as np
import torch
from torchvision import datasets, transforms


def get_data_loader(data_dir, batch_size=32, train=True):
    """Return a loader of (images, labels) with pixels scaled to [-1, 1].

    ToTensor turns pixels from 0-255 into 0-1. Normalize then computes
    (pixel - 0.5) / 0.5, which gives -1 to 1, the same range as the generator's
    Tanh output. Real and fake images must share a range, or the discriminator
    could tell them apart by brightness alone.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    # download=True fetches MNIST the first time and reuses the files afterward.
    dataset = datasets.MNIST(root=data_dir, train=train, download=True, transform=transform)
    # drop_last skips a final short batch, whose BatchNorm statistics would be noisy.
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=train, drop_last=train,
    )


def get_cifar10_tensor(data_dir, train=True):
    """Return every CIFAR-10 image as one uint8 tensor of shape (N, 3, 32, 32).

    The generative models do not use labels. Keeping all 50,000 training images in
    memory as bytes takes about 150 MB and avoids decoding images one at a time,
    which is the slowest part of a CPU training loop.
    """
    # download=True checks the files first and only downloads when they are missing.
    dataset = datasets.CIFAR10(root=data_dir, train=train, download=True)
    # dataset.data is a NumPy array (N, 32, 32, 3): height, width, then the 3 colours.
    pixels = torch.from_numpy(np.ascontiguousarray(dataset.data))
    return pixels.permute(0, 3, 1, 2).contiguous()  # PyTorch wants (N, channels, H, W).


def to_model_range(batch_uint8):
    """Convert 0-255 integers to floats in [-1, 1], the range both models work in."""
    return batch_uint8.float().div(127.5).sub(1.0)  # 0 -> -1, 127.5 -> 0, 255 -> 1.


def random_batches(images, batch_size, generator=None, flip=True):
    """Yield shuffled float batches in [-1, 1] for one pass over `images`.

    flip=True mirrors each image left-to-right with probability 0.5. A mirrored
    car is still a car, so this doubles the variety of training pictures for free.
    """
    order = torch.randperm(images.size(0), generator=generator)  # A random order.
    for start in range(0, images.size(0) - batch_size + 1, batch_size):  # Full batches only.
        batch = to_model_range(images[order[start:start + batch_size]])
        if flip:
            mirror = torch.rand(batch.size(0), generator=generator) < 0.5  # True for about half.
            batch[mirror] = batch[mirror].flip(dims=[3])  # dims=[3] is the width axis.
        yield batch
