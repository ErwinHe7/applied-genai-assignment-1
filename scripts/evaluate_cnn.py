"""Reproduce the saved CNN's official CIFAR-10 test metrics (no training)."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from app.cnn import AssignmentCNN
from app.preprocessing import inference_transform
from scripts.train_cnn import evaluate, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models/cifar10_cnn.pt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    model = AssignmentCNN().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    dataset = CIFAR10(str(args.data_dir), train=False, download=True,
                      transform=inference_transform())
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    result = {"checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "test": evaluate(model, loader, device, per_class=True)}
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
