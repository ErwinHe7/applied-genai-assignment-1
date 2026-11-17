"""Evaluate the trained diffusion model and install it for the API.

Run from the repository root after training:  python -m scripts.evaluate_diffusion
Writes models/cifar10_diffusion.pt, models/diffusion_training_metrics.json, and figures in examples/.
"""

import argparse
import json
from pathlib import Path
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torchvision.utils import make_grid

from helper_lib.data_loader import get_cifar10_tensor, to_model_range
from helper_lib.generator import diffusion_sample, image_grid, to_unit_range
from helper_lib.utils import load_diffusion, sha256_file

ROOT = Path(__file__).resolve().parents[1]
TIMESTEPS_TO_TEST = [50, 250, 500, 750, 950]


def loss_curve(history, path):
    steps = [row["step"] for row in history]
    losses = [row["loss"] for row in history]
    figure, axis = plt.subplots(figsize=(6.4, 2.6), dpi=200, facecolor="#fcfcfb")
    axis.set_facecolor("#fcfcfb")
    axis.plot(steps, losses, color="#2a78d6", linewidth=1.8)
    axis.set_xlabel("Training step", fontsize=9, color="#52514e")
    axis.set_ylabel("Noise-prediction MSE", fontsize=9, color="#52514e")
    axis.set_yscale("log")
    axis.grid(axis="y", color="#e6e5e0", linewidth=0.7)
    axis.tick_params(colors="#52514e", labelsize=8, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, facecolor="#fcfcfb")
    plt.close(figure)


def forward_process_figure(model, image, path):
    """Show one test image at increasing noise levels: what the UNet learns to undo."""
    steps = [0, 100, 250, 500, 750, 999]
    noise = torch.randn(image.shape, generator=torch.Generator().manual_seed(7))
    noisy = [model.add_noise(image[None], torch.tensor([t]), noise[None])[0] for t in steps]
    row = make_grid(to_unit_range(torch.stack(noisy)), nrow=len(steps), padding=2, pad_value=1.0)
    picture = Image.fromarray(row.mul(255).round().byte().permute(1, 2, 0).numpy(), mode="RGB")
    picture.resize((picture.width * 4, picture.height * 4), Image.NEAREST).save(path)
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/diffusion")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--test-images", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run = ROOT / args.run_dir
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    model = load_diffusion(run / "final_ema.pt", channels=config["unet_channels"])

    # Held-out check: how well does the model predict noise on test images it never saw?
    test = to_model_range(get_cifar10_tensor(ROOT / args.data_dir, train=False)[: args.test_images])
    source = torch.Generator().manual_seed(1234)
    noise = torch.randn(test.shape, generator=source)
    denoising = {}
    with torch.inference_mode():
        for t in TIMESTEPS_TO_TEST:
            errors = []
            for start in range(0, test.size(0), 250):
                x0, eps = test[start:start + 250], noise[start:start + 250]
                timesteps = torch.full((x0.size(0),), t, dtype=torch.long)
                predicted = model(model.add_noise(x0, timesteps, eps), timesteps)
                errors.append(((predicted - eps) ** 2).mean(dim=(1, 2, 3)))
            denoising[str(t)] = round(torch.cat(errors).mean().item(), 4)

    examples = ROOT / "examples"
    examples.mkdir(exist_ok=True)
    started = time.time()
    samples = diffusion_sample(model, 64, steps=50, seed=42)
    sampling_seconds = time.time() - started
    image_grid(samples, scale=3).save(examples / "diffusion_samples_seed42.png")
    noise_steps = forward_process_figure(model, test[3], examples / "diffusion_forward_process.png")
    loss_curve(history, examples / "diffusion_loss_curve.png")

    target = ROOT / "models" / "cifar10_diffusion.pt"
    shutil.copyfile(run / "final_ema.pt", target)
    metadata = {
        "config": config,
        "history": history,
        "evaluation": {
            "test_images": test.size(0),
            "noise_prediction_mse_by_timestep": denoising,
            "zero_prediction_baseline_mse": 1.0,
            "note": ("Mean squared error of the predicted noise on CIFAR-10 test images, "
                     "lower is better. Always predicting zero noise scores 1.0."),
            "seconds_for_64_samples_50_steps": round(sampling_seconds, 2),
            "sampling_threads": args.threads,
            "forward_process_figure_timesteps": noise_steps,
        },
        "checkpoint": "EMA weights at the final training step",
        "checkpoint_sha256": sha256_file(target),
    }
    (ROOT / "models" / "diffusion_training_metrics.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata["evaluation"], indent=2))


if __name__ == "__main__":
    main()
