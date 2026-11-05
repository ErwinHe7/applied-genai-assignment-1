"""Train the Assignment 3 GAN on MNIST, saving snapshots for later evaluation.

Run from the repository root:  python -m scripts.train_gan
"""

import argparse
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch import nn, optim

from helper_lib.data_loader import get_data_loader
from helper_lib.generator import digit_grid, sample_digits
from helper_lib.model import get_model
from helper_lib.trainer import train_gan
from helper_lib.utils import save_gan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="runs/gan")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=5560)
    parser.add_argument("--snapshot-every", type=int, default=5)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    loader = get_data_loader(args.data_dir, batch_size=args.batch_size, train=True)
    model = get_model("GAN")
    criterion = nn.BCEWithLogitsLoss()
    optimizer = {
        name: optim.Adam(getattr(model, name).parameters(), lr=args.learning_rate,
                         betas=(args.beta1, 0.999))
        for name in ("generator", "discriminator")
    }

    history = []
    started = time.time()

    def on_epoch_end(epoch, metrics):
        history.append({"epoch": epoch, **metrics, "elapsed_seconds": round(time.time() - started, 1)})
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if epoch == 1 or epoch % args.snapshot_every == 0 or epoch == args.epochs:
            save_gan(model, output / f"epoch_{epoch:03d}.pt")
            digit_grid(sample_digits(model, 64, device, seed=0), scale=2).save(output / f"epoch_{epoch:03d}.png")

    train_gan(model, loader, criterion, optimizer, device=device, epochs=args.epochs,
              on_epoch_end=on_epoch_end)

    config = {
        "dataset": "MNIST train (60,000 images; drop_last leaves 468 batches per epoch at batch size 128)",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "Adam for each network",
        "learning_rate": args.learning_rate,
        "betas": [args.beta1, 0.999],
        "loss": "BCEWithLogitsLoss with non-saturating generator loss",
        "noise": "standard normal, 100 dimensions",
        "weight_initialization": "DCGAN normal(0, 0.02)",
        "seed": args.seed,
        "device": device,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "training_seconds": round(time.time() - started, 1),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
