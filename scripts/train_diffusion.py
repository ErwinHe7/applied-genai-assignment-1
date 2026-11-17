"""Train the Assignment 4 diffusion model on CIFAR-10 within a wall-clock budget.

Run from the repository root:  python -m scripts.train_diffusion --max-minutes 100
Training stops after the time budget, saving a resumable checkpoint every few minutes.
Run the same command with --resume to continue an interrupted run.
"""

import argparse
import copy
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from helper_lib.data_loader import get_cifar10_tensor, random_batches
from helper_lib.generator import diffusion_sample, image_grid
from helper_lib.model import DiffusionModel
from helper_lib.trainer import diffusion_train_step, update_ema


def parse_channels(text):
    return tuple(int(value) for value in text.split(","))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="runs/diffusion")
    parser.add_argument("--max-minutes", type=float, default=100)
    parser.add_argument("--max-steps", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--channels", type=parse_channels, default=(32, 64, 128, 128))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=5560)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--sample-every", type=int, default=1000)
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

    images = get_cifar10_tensor(args.data_dir, train=True)  # (50000, 3, 32, 32) bytes.
    model = DiffusionModel(channels=args.channels)
    ema_model = copy.deepcopy(model).eval()  # The averaged copy used for sampling.
    for parameter in ema_model.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    step, history, elapsed_before = 0, [], 0.0
    if args.resume and checkpoint_path.is_file():
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        ema_model.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        step, elapsed_before = state["step"], state["elapsed_seconds"]
        history = json.loads((output / "history.json").read_text(encoding="utf-8"))
        torch.manual_seed(args.seed + step)  # New, but still reproducible, batches after resuming.
        print(f"Resumed at step {step}", flush=True)

    started = time.time()
    last_checkpoint = started
    shuffle = torch.Generator().manual_seed(args.seed + step)
    running = []

    def save_checkpoint():
        torch.save({"model": model.state_dict(), "ema": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(), "step": step,
                    "elapsed_seconds": elapsed_before + time.time() - started}, checkpoint_path)
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    def out_of_time():
        return time.time() - started >= args.max_minutes * 60 or step >= args.max_steps

    model.train()
    epoch = step * args.batch_size // images.size(0)
    while not out_of_time():
        epoch += 1
        for batch in random_batches(images, args.batch_size, generator=shuffle):
            # Linear warm-up: start with tiny steps while Adam's statistics settle.
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate * min(1.0, (step + 1) / args.warmup_steps)
            running.append(diffusion_train_step(model, batch, optimizer))
            step += 1
            # EMA warm-up: average over fewer steps early on, when weights change fastest.
            update_ema(ema_model, model, decay=min(args.ema_decay, (1 + step) / (10 + step)))
            if step % args.log_every == 0:
                row = {"step": step, "epoch": epoch, "loss": sum(running) / len(running),
                       "elapsed_seconds": round(elapsed_before + time.time() - started, 1)}
                history.append(row)
                running = []
                print(json.dumps(row), flush=True)
            if step % args.sample_every == 0:
                grid = image_grid(diffusion_sample(ema_model, 64, steps=50, seed=0), scale=2)
                grid.save(output / f"samples_step_{step:06d}.png")
            if time.time() - last_checkpoint >= args.checkpoint_minutes * 60:
                save_checkpoint()
                last_checkpoint = time.time()
            if out_of_time():
                break

    save_checkpoint()
    torch.save(ema_model.state_dict(), output / "final_ema.pt")
    image_grid(diffusion_sample(ema_model, 64, steps=50, seed=0), scale=2).save(output / "samples_final.png")
    config = {
        "dataset": "CIFAR-10 training images (50,000), pixels scaled to [-1, 1], random horizontal flips",
        "objective": "DDPM noise prediction: mean squared error between true and predicted noise",
        "timesteps": model.timesteps,
        "beta_schedule": "linear, 0.0001 to 0.02",
        "unet_channels": list(args.channels),
        "time_embedding": "sinusoidal, 64 dimensions, max period 10000, then a 2-layer MLP to 256",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": step,
        "batch_size": args.batch_size,
        "images_seen": step * args.batch_size,
        "epochs_equivalent": round(step * args.batch_size / images.size(0), 2),
        "optimizer": "AdamW, no weight decay",
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "gradient_clip_norm": 1.0,
        "ema_decay": args.ema_decay,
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
