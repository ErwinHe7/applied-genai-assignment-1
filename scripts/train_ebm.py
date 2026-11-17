"""Train the Assignment 4 energy-based model on CIFAR-10 within a wall-clock budget.

Run from the repository root:  python -m scripts.train_ebm --max-minutes 100
Uses contrastive divergence with Langevin sampling and a replay buffer
(Du & Mordatch, 2019). Run the same command with --resume to continue.
"""

import argparse
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from helper_lib.data_loader import get_cifar10_tensor, random_batches
from helper_lib.generator import ebm_sample, image_grid, to_unit_range
from helper_lib.model import CIFAR_SHAPE, EnergyModel
from helper_lib.trainer import ReplayBuffer, ebm_train_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="runs/ebm")
    parser.add_argument("--max-minutes", type=float, default=100)
    parser.add_argument("--max-steps", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--langevin-steps", type=int, default=60)
    parser.add_argument("--step-size", type=float, default=10.0)
    parser.add_argument("--noise-std", type=float, default=0.005)
    parser.add_argument("--grad-clip", type=float, default=0.03)
    parser.add_argument("--buffer-size", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=5560)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--sample-every", type=int, default=250)
    parser.add_argument("--checkpoint-minutes", type=float, default=5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoint.pt"

    images = get_cifar10_tensor(args.data_dir, train=True)
    model = EnergyModel(width=args.width)
    # beta1 = 0: no momentum, because the target (the sample distribution) keeps moving.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.0, 0.999))
    sampling_source = torch.Generator().manual_seed(args.seed)
    buffer = ReplayBuffer(CIFAR_SHAPE, max_size=args.buffer_size, generator=sampling_source)
    step, history, elapsed_before = 0, [], 0.0
    if args.resume and checkpoint_path.is_file():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        buffer.images = state["buffer"]
        step, elapsed_before = state["step"], state["elapsed_seconds"]
        history = json.loads((output / "history.json").read_text(encoding="utf-8"))
        sampling_source.manual_seed(args.seed + step)
        print(f"Resumed at step {step}", flush=True)

    started = time.time()
    last_checkpoint = started
    shuffle = torch.Generator().manual_seed(args.seed + step)
    running = {}

    def save_checkpoint():
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "buffer": buffer.images, "step": step,
                    "elapsed_seconds": elapsed_before + time.time() - started}, checkpoint_path)
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    def out_of_time():
        return time.time() - started >= args.max_minutes * 60 or step >= args.max_steps

    model.train()
    epoch = step * args.batch_size // images.size(0)
    while not out_of_time():
        epoch += 1
        for batch in random_batches(images, args.batch_size, generator=shuffle):
            metrics = ebm_train_step(model, batch, buffer, optimizer, alpha=args.alpha,
                                     langevin_steps=args.langevin_steps, step_size=args.step_size,
                                     noise_std=args.noise_std, grad_clip=args.grad_clip,
                                     generator=sampling_source)
            step += 1
            for name, value in metrics.items():
                running.setdefault(name, []).append(value)
            if step % args.log_every == 0:
                row = {"step": step, "epoch": epoch,
                       **{name: sum(values) / len(values) for name, values in running.items()},
                       "elapsed_seconds": round(elapsed_before + time.time() - started, 1)}
                history.append(row)
                running = {}
                print(json.dumps(row), flush=True)
            if step % args.sample_every == 0:
                image_grid(to_unit_range(buffer.images[:64]), scale=2).save(output / f"buffer_step_{step:06d}.png")
            if time.time() - last_checkpoint >= args.checkpoint_minutes * 60:
                save_checkpoint()
                last_checkpoint = time.time()
            if out_of_time():
                break

    save_checkpoint()
    torch.save(model.state_dict(), output / "final.pt")
    image_grid(to_unit_range(buffer.images[:64]), scale=2).save(output / "buffer_final.png")
    image_grid(ebm_sample(model, 64, steps=256, seed=0), scale=2).save(output / "samples_from_noise.png")
    config = {
        "dataset": "CIFAR-10 training images (50,000), pixels scaled to [-1, 1], random horizontal flips",
        "objective": "contrastive divergence: mean E(real) - mean E(sampled) + alpha * (E(real)^2 + E(sampled)^2)",
        "alpha": args.alpha,
        "width": args.width,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": step,
        "batch_size": args.batch_size,
        "images_seen": step * args.batch_size,
        "epochs_equivalent": round(step * args.batch_size / images.size(0), 2),
        "optimizer": "Adam, betas (0.0, 0.999)",
        "learning_rate": args.learning_rate,
        "langevin_steps_per_update": args.langevin_steps,
        "langevin_step_size": args.step_size,
        "langevin_noise_std": args.noise_std,
        "langevin_gradient_clip": args.grad_clip,
        "replay_buffer": f"{args.buffer_size} images, 5% of chains restart from uniform noise",
        "seed": args.seed,
        "threads": args.threads,
        "device": "cpu",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "training_seconds": round(elapsed_before + time.time() - started, 1),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config, indent=2), flush=True)


if __name__ == "__main__":
    main()
