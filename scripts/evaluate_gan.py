"""Pick the best training snapshot and measure how digit-like its output is.

A GAN has no accuracy score, so this script trains a small, separate MNIST
classifier and uses it two ways:
  * FID: compares the classifier's features for real and generated digits.
    Lower is better. This chooses the snapshot, using training images only.
  * Class balance: labels generated digits. A collapsed GAN draws few digits.

Run from the repository root after training:  python -m scripts.evaluate_gan
"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn, optim
from torchvision import datasets, transforms

from helper_lib.generator import digit_grid, sample_digits
from helper_lib.utils import load_gan, sha256_file

SAMPLES = 10000


class DigitClassifier(nn.Module):
    """Small CNN used only to measure the GAN. It is not deployed."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 64), nn.ReLU(),
        )
        self.head = nn.Linear(64, 10)

    def forward(self, images):
        return self.head(self.body(images))


def load_mnist(data_dir, train):
    """Return all images as one tensor scaled to [-1, 1], plus the labels."""
    dataset = datasets.MNIST(data_dir, train=train, download=True, transform=transforms.ToTensor())
    images = dataset.data.unsqueeze(1).float().div(255).sub(0.5).div(0.5)
    return images, dataset.targets


def train_classifier(images, labels, epochs=3, batch_size=256):
    model = DigitClassifier()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        for batch in torch.randperm(len(images)).split(batch_size):
            optimizer.zero_grad()
            criterion(model(images[batch]), labels[batch]).backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def features_and_predictions(classifier, images):
    features, probabilities = [], []
    for batch in images.split(512):
        feature = classifier.body(batch)
        features.append(feature)
        probabilities.append(torch.softmax(classifier.head(feature), dim=1))
    return torch.cat(features).numpy().astype(np.float64), torch.cat(probabilities)


def fid(features_a, features_b):
    """Frechet distance between Gaussian fits of two feature sets."""
    mean_a, mean_b = features_a.mean(0), features_b.mean(0)
    cov_a, cov_b = np.cov(features_a, rowvar=False), np.cov(features_b, rowvar=False)
    # Trace of the matrix square root equals the sum of square roots of eigenvalues.
    eigenvalues = np.linalg.eigvals(cov_a @ cov_b).real.clip(min=0)
    return float(((mean_a - mean_b) ** 2).sum() + np.trace(cov_a + cov_b) - 2 * np.sqrt(eigenvalues).sum())


def generated(model, seed=2026):
    """Return generated images in [-1, 1], the classifier's input range."""
    return sample_digits(model, SAMPLES, seed=seed).sub(0.5).div(0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--run-dir", default="runs/gan")
    parser.add_argument("--seed", type=int, default=5560)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    run = Path(args.run_dir)

    train_images, train_labels = load_mnist(args.data_dir, train=True)
    test_images, test_labels = load_mnist(args.data_dir, train=False)
    classifier = train_classifier(train_images, train_labels)
    test_features, test_probabilities = features_and_predictions(classifier, test_images)
    accuracy = (test_probabilities.argmax(1) == test_labels).float().mean().item()
    reference = torch.randperm(len(train_images))[:SAMPLES]
    train_features, _ = features_and_predictions(classifier, train_images[reference])

    scores = []
    for snapshot in sorted(run.glob("epoch_*.pt")):
        features, _ = features_and_predictions(classifier, generated(load_gan(snapshot)))
        scores.append({"epoch": int(snapshot.stem.split("_")[1]), "fid_vs_train": fid(train_features, features)})
        print(scores[-1], flush=True)
    best = min(scores, key=lambda score: score["fid_vs_train"])
    best_path = run / f"epoch_{best['epoch']:03d}.pt"

    model = load_gan(best_path)
    features, probabilities = features_and_predictions(classifier, generated(model))
    predicted = probabilities.argmax(1)
    counts = torch.bincount(predicted, minlength=10).tolist()
    confidence = probabilities.max(1).values

    Path("models").mkdir(exist_ok=True)
    shutil.copyfile(best_path, "models/mnist_gan.pt")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    metadata = {
        "checkpoint_sha256": sha256_file("models/mnist_gan.pt"),
        "selected_epoch": best["epoch"],
        "selection_rule": "lowest FID against 10,000 training images among saved snapshots",
        "config": config,
        "snapshot_scores": scores,
        "evaluation": {
            "generated_samples": SAMPLES,
            "classifier_test_accuracy": accuracy,
            "fid_vs_test": fid(test_features, features),
            "fid_real_train_vs_real_test": fid(train_features, test_features),
            "predicted_class_counts": dict(zip(map(str, range(10)), counts)),
            "real_test_class_counts": dict(zip(map(str, range(10)), torch.bincount(test_labels).tolist())),
            "mean_classifier_confidence": confidence.mean().item(),
            "share_confidence_above_0_9": (confidence > 0.9).float().mean().item(),
        },
        "history": history,
    }
    Path("models/gan_training_metrics.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    Path("examples").mkdir(exist_ok=True)
    digit_grid(sample_digits(model, 64, seed=42), scale=3).save("examples/gan_samples_seed42.png")
    for epoch in (1, 10, best["epoch"]):  # Show how the same noise improves over training.
        shutil.copyfile(run / f"epoch_{epoch:03d}.png", f"examples/gan_epoch_{epoch:03d}.png")
    print(json.dumps({key: metadata[key] for key in ("selected_epoch", "evaluation")}, indent=2))


if __name__ == "__main__":
    main()
