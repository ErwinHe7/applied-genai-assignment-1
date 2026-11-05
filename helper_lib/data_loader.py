"""Load the MNIST digits the way the GAN needs them."""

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
