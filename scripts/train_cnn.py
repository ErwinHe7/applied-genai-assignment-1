"""Train the exact assignment CNN on CIFAR-10 and evaluate the chosen model.

Example: python scripts/train_cnn.py --epochs 20 --batch-size 128 --workers 0
The official test set is evaluated only after validation chooses a checkpoint.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import PIL
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
import torchvision
from torchvision.datasets import CIFAR10

from app.cnn import AssignmentCNN, CIFAR10_CLASSES
from app.preprocessing import PREPROCESSING, inference_transform


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def seed_worker(_worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    return torch.device(requested)


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             per_class: bool = False) -> dict:
    model.eval()
    loss_total, correct, total = 0.0, 0, 0
    confusion = torch.zeros((10, 10), dtype=torch.int64)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        predictions = logits.argmax(dim=1)
        loss_total += criterion(logits, targets).item()
        correct += (predictions == targets).sum().item()
        total += targets.numel()
        if per_class:
            pairs = targets.cpu() * 10 + predictions.cpu()
            confusion += torch.bincount(pairs, minlength=100).reshape(10, 10)
    result = {"samples": total, "loss": loss_total / total,
              "correct": correct, "accuracy": correct / total}
    if per_class:
        result["confusion_matrix"] = confusion.tolist()
        result["per_class_accuracy"] = {
            name: confusion[index, index].item() / confusion[index].sum().item()
            for index, name in enumerate(CIFAR10_CLASSES)
        }
    return result


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def train(args: argparse.Namespace) -> None:
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("Epochs/batch size must be positive; workers cannot be negative.")
    if args.threads:
        torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(args.seed)
    device = select_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "cifar10_cnn.pt"
    metrics_path = args.output_dir / "training_metrics.json"

    full_training = CIFAR10(str(args.data_dir), train=True, download=True,
                           transform=inference_transform())
    if tuple(full_training.classes) != CIFAR10_CLASSES:
        raise RuntimeError("Unexpected CIFAR-10 class ordering.")
    training, validation = random_split(
        full_training, [45000, 5000], generator=torch.Generator().manual_seed(args.seed)
    )
    loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.workers,
                     "pin_memory": device.type == "cuda",
                     "persistent_workers": args.workers > 0,
                     "worker_init_fn": seed_worker}
    training_loader = DataLoader(
        training, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
        **loader_kwargs,
    )
    validation_loader = DataLoader(validation, shuffle=False, **loader_kwargs)
    model = AssignmentCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    metadata = {
        "schema_version": 1,
        "architecture": "AssignmentCNN",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "class_names": list(CIFAR10_CLASSES),
        "preprocessing": PREPROCESSING,
        "dataset": "CIFAR-10",
        "dataset_source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "split": {"training": len(training), "validation": len(validation),
                  "test": 10000, "seed": args.seed,
                  "training_indices_sha256": hashlib.sha256(
                      np.asarray(training.indices, dtype="<i8").tobytes()).hexdigest(),
                  "validation_indices_sha256": hashlib.sha256(
                      np.asarray(validation.indices, dtype="<i8").tobytes()).hexdigest()},
        "training": {"seed": args.seed, "epochs_requested": args.epochs,
                     "batch_size": args.batch_size, "optimizer": "AdamW",
                     "initial_learning_rate": args.learning_rate,
                     "weight_decay": args.weight_decay,
                     "scheduler": "CosineAnnealingLR", "augmentation": "none",
                     "device": str(device), "threads": torch.get_num_threads(),
                     "loader_workers": args.workers,
                     "device_name": (torch.cuda.get_device_name(device)
                                     if device.type == "cuda" else "CPU"),
                     "deterministic_algorithms": True,
                     "torch_version": str(torch.__version__),
                     "torchvision_version": str(torchvision.__version__),
                     "pillow_version": PIL.__version__,
                     "numpy_version": np.__version__,
                     "started_at_utc": datetime.now(timezone.utc).isoformat()},
        "checkpoint_selection": "highest validation accuracy; lower loss breaks ties",
        "checkpoint_format": "PyTorch state_dict; load with weights_only=True",
        "checkpoint": checkpoint_path.name,
        "history": [],
    }
    best_accuracy, best_loss, best_epoch = -1.0, float("inf"), 0
    started = time.perf_counter()
    print(f"Training on {device}; {len(training)} train / {len(validation)} validation; "
          f"{metadata['parameter_count']:,} parameters; threads={torch.get_num_threads()}", flush=True)
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_total, correct, total = 0.0, 0, 0
        learning_rate = optimizer.param_groups[0]["lr"]
        for batch_index, (images, targets) in enumerate(training_loader, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * targets.numel()
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += targets.numel()
            if batch_index % 100 == 0:
                print(f"epoch={epoch} batch={batch_index}/{len(training_loader)} "
                      f"loss={loss_total/total:.4f} accuracy={correct/total:.4f}", flush=True)
        validation_result = evaluate(model, validation_loader, device)
        record = {"epoch": epoch, "learning_rate": learning_rate,
                  "training": {"loss": loss_total / total, "accuracy": correct / total,
                               "samples": total}, "validation": validation_result,
                  "duration_seconds": time.perf_counter() - epoch_start}
        metadata["history"].append(record)
        if (validation_result["accuracy"] > best_accuracy or
                (validation_result["accuracy"] == best_accuracy and
                 validation_result["loss"] < best_loss)):
            best_accuracy, best_loss = validation_result["accuracy"], validation_result["loss"]
            best_epoch = epoch
            temporary = checkpoint_path.with_suffix(".pt.tmp")
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()},
                       temporary)
            temporary.replace(checkpoint_path)
            metadata["validation"] = {**validation_result, "selected_epoch": best_epoch}
        scheduler.step()
        save_json(metrics_path, metadata)
        print(f"epoch={epoch}/{args.epochs} train_acc={correct/total:.4f} "
              f"val_acc={validation_result['accuracy']:.4f} "
              f"seconds={record['duration_seconds']:.1f} best_epoch={best_epoch}", flush=True)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    # Instantiate/use the untouched official test partition only after checkpoint selection.
    test_dataset = CIFAR10(str(args.data_dir), train=False, download=False,
                           transform=inference_transform())
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    metadata["test"] = evaluate(model, test_loader, device, per_class=True)
    metadata["test"]["evaluation_count"] = 1
    # Fixed first ten test indices supply reviewable examples without cherry-picking.
    examples_dir = ROOT / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)
    example_records = []
    with torch.inference_mode():
        for index in range(10):
            image = Image.fromarray(test_dataset.data[index])
            filename = f"cifar10_test_{index}.png"
            image.save(examples_dir / filename)
            logits = model(inference_transform()(image).unsqueeze(0).to(device))
            probabilities = logits.softmax(dim=1)[0].cpu()
            predicted_index = int(probabilities.argmax().item())
            true_index = int(test_dataset.targets[index])
            example_records.append({
                "file": filename, "official_test_index": index,
                "true_class": CIFAR10_CLASSES[true_index], "true_class_index": true_index,
                "predicted_class": CIFAR10_CLASSES[predicted_index],
                "predicted_class_index": predicted_index,
                "confidence": float(probabilities[predicted_index].item()),
            })
    save_json(examples_dir / "labels.json", {
        "dataset": "CIFAR-10 official test set",
        "selection": "fixed first ten indices, selected without consulting predictions",
        "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
        "examples": example_records,
    })
    metadata["checkpoint_sha256"] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    metadata["training"]["epochs_completed"] = args.epochs
    metadata["training"]["duration_seconds"] = time.perf_counter() - started
    metadata["training"]["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(metrics_path, metadata)
    print(f"Selected epoch {best_epoch}: val={best_accuracy:.4f}; "
          f"test={metadata['test']['accuracy']:.4f}. Saved {checkpoint_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
