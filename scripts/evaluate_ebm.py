"""Evaluate the trained energy-based model and install it for the API.

Run from the repository root after training:  python -m scripts.evaluate_ebm
Writes models/cifar10_ebm.pt, models/ebm_chain_bank.pt (1,024 stored Langevin chains drawn at random
from the final replay buffer), models/ebm_training_metrics.json, and figures in examples/.
"""

import argparse
import json
from pathlib import Path
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

from helper_lib.data_loader import get_cifar10_tensor, to_model_range
from helper_lib.generator import ebm_sample, ebm_sample_from_chains, image_grid, to_unit_range
from helper_lib.utils import load_energy_model, sha256_file

ROOT = Path(__file__).resolve().parents[1]
BANK_SIZE = 1024
BANK_SEED = 2026


def energy_curve(history, path):
    """Average energy of real and Langevin-sampled images during training."""
    steps = [row["step"] for row in history]
    figure, axis = plt.subplots(figsize=(6.4, 2.6), dpi=200, facecolor="#fcfcfb")
    axis.set_facecolor("#fcfcfb")
    axis.plot(steps, [row["real_energy"] for row in history], color="#2a78d6", linewidth=1.8,
              label="Real CIFAR-10 images")
    axis.plot(steps, [row["fake_energy"] for row in history], color="#eb6834", linewidth=1.8,
              label="Langevin samples")
    axis.axhline(0, color="#b7b6b0", linewidth=0.8)
    axis.set_xlabel("Training step", fontsize=9, color="#52514e")
    axis.set_ylabel("Average energy", fontsize=9, color="#52514e")
    axis.grid(axis="y", color="#e6e5e0", linewidth=0.7)
    axis.tick_params(colors="#52514e", labelsize=8, length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    legend = axis.legend(frameon=False, fontsize=8)
    for text in legend.get_texts():
        text.set_color("#52514e")
    figure.tight_layout()
    figure.savefig(path, facecolor="#fcfcfb")
    plt.close(figure)


def energies(model, images):
    with torch.inference_mode():
        return torch.cat([model(images[start:start + 500]) for start in range(0, images.size(0), 500)])


def diversity(images):
    """Average per-pixel standard deviation across a set of images; near 0 means near-identical images."""
    return round(images.std(dim=0).mean().item(), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/ebm")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--test-images", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run = ROOT / args.run_dir
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    model = load_energy_model(run / "final.pt", width=config["width"])
    buffer = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)["buffer"]

    test = to_model_range(get_cifar10_tensor(ROOT / args.data_dir, train=False)[: args.test_images])
    noise = torch.rand(test.shape, generator=torch.Generator().manual_seed(99)) * 2 - 1
    real_energy, noise_energy = energies(model, test), energies(model, noise)
    # Share of (real, noise) pairs where the real image gets the lower energy (1.0 = always).
    ranking = (real_energy[:, None] < noise_energy[None, :]).float().mean().item()

    sampling = {"step_size": config["langevin_step_size"], "noise_std": config["langevin_noise_std"],
                "grad_clip": config["langevin_gradient_clip"]}
    # The chain bank: a fixed-seed random draw from the whole final replay buffer, stored as bytes.
    # Nothing is filtered out; about 5% of training chains restart from noise, so a few look grainy.
    picks = torch.randperm(buffer.size(0), generator=torch.Generator().manual_seed(BANK_SEED))[:BANK_SIZE]
    bank = ((buffer[picks] + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
    bank_path = ROOT / "models" / "ebm_chain_bank.pt"
    torch.save(bank, bank_path)

    started = time.time()
    chain_samples = ebm_sample_from_chains(model, bank, 64, steps=60, seed=42, **sampling)  # [0, 1]
    chain_seconds = time.time() - started
    started = time.time()
    noise_samples = ebm_sample(model, 64, steps=256, seed=42, **sampling)
    noise_seconds = time.time() - started
    chain_energy = energies(model, chain_samples * 2 - 1)
    noise_sample_energy = energies(model, noise_samples * 2 - 1)
    start_energy = energies(model, torch.rand((64, 3, 32, 32), generator=torch.Generator().manual_seed(42)) * 2 - 1)
    buffer_energy = energies(model, buffer[:2000])
    # Smooth random colour blobs: 4 x 4 random colours, enlarged to 32 x 32.
    blobs = F.interpolate(torch.rand((500, 3, 4, 4), generator=torch.Generator().manual_seed(5)) * 2 - 1,
                          size=32, mode="bilinear", align_corners=False)
    blob_energy = energies(model, blobs)

    examples = ROOT / "examples"
    examples.mkdir(exist_ok=True)
    image_grid(chain_samples, scale=3).save(examples / "ebm_samples_seed42.png")
    image_grid(noise_samples, scale=3).save(examples / "ebm_samples_from_noise_seed42.png")
    energy_curve(history, examples / "ebm_energy_curve.png")

    target = ROOT / "models" / "cifar10_ebm.pt"
    shutil.copyfile(run / "final.pt", target)

    def summary(values):
        return {"mean": round(values.mean().item(), 4), "std": round(values.std().item(), 4)}

    metadata = {
        "config": config,
        "history": history,
        "chain_bank": {
            "file": "models/ebm_chain_bank.pt",
            "images": BANK_SIZE,
            "rule": f"random draw (seed {BANK_SEED}) from all {buffer.size(0)} final replay-buffer chains, none removed",
            "dtype": "uint8, pixels 0-255",
            "sha256": sha256_file(bank_path),
        },
        "evaluation": {
            "test_images": test.size(0),
            "energy_cifar10_test": summary(real_energy),
            "energy_uniform_noise": summary(noise_energy),
            "energy_smooth_random_colour_blobs": summary(blob_energy),
            "energy_replay_buffer": summary(buffer_energy),
            "chain_samples_60_steps": {"energy": summary(chain_energy), "diversity": diversity(chain_samples * 2 - 1)},
            "noise_start_samples_256_steps": {"energy": summary(noise_sample_energy),
                                              "starting_noise_energy": summary(start_energy),
                                              "diversity": diversity(noise_samples * 2 - 1)},
            "diversity_cifar10_test": diversity(test[:64]),
            "share_of_pairs_real_below_noise": round(ranking, 4),
            "reference_energies": {
                "cifar10_test_mean": round(real_energy.mean().item(), 4),
                "uniform_noise_mean": round(noise_energy.mean().item(), 4),
                "chain_samples_mean": round(chain_energy.mean().item(), 4),
                "noise_start_samples_mean": round(noise_sample_energy.mean().item(), 4),
            },
            "seconds_for_64_chain_samples_60_steps": round(chain_seconds, 2),
            "seconds_for_64_noise_samples_256_steps": round(noise_seconds, 2),
            "sampling_threads": args.threads,
            "note": ("The model separates real images from uniform noise, but low energy does not imply "
                     "realism: Langevin chains started from noise reach a grainy texture whose energy is "
                     "below that of real images. The API therefore continues stored training chains by default."),
        },
        "checkpoint": "weights at the final training step",
        "checkpoint_sha256": sha256_file(target),
    }
    (ROOT / "models" / "ebm_training_metrics.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata["evaluation"], indent=2))


if __name__ == "__main__":
    main()
