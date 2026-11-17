"""Unit tests for the Assignment 4 diffusion and energy-based models."""

import math

import pytest
import torch

from helper_lib.data_loader import random_batches, to_model_range
from helper_lib.generator import (diffusion_sample, diffusion_timesteps, ebm_sample, ebm_sample_from_chains,
                                  image_grid, langevin_sample)
from helper_lib.model import (CIFAR_SHAPE, DiffusionModel, DiffusionUNet, EnergyModel,
                              SinusoidalTimeEmbedding, get_model)
from helper_lib.trainer import ReplayBuffer, diffusion_train_step, ebm_train_step, update_ema

torch.set_num_threads(1)


def test_sinusoidal_embedding_values_for_theory_question_2():
    embedding = SinusoidalTimeEmbedding(8)(torch.tensor([1]))[0]
    expected = [math.sin(1), math.sin(0.1), math.sin(0.01), math.sin(0.001),
                math.cos(1), math.cos(0.1), math.cos(0.01), math.cos(0.001)]
    assert torch.allclose(embedding, torch.tensor(expected), atol=1e-6)


def test_sinusoidal_embedding_shape_range_and_uniqueness():
    embedding = SinusoidalTimeEmbedding(64)(torch.arange(1000))
    assert embedding.shape == (1000, 64)
    assert embedding.abs().max() <= 1.0
    assert torch.unique(embedding.round(decimals=5), dim=0).size(0) == 1000
    with pytest.raises(ValueError):
        SinusoidalTimeEmbedding(7)


def test_unet_predicts_noise_with_the_input_shape_and_reaches_4x4():
    unet = DiffusionUNet()
    x = torch.randn(2, *CIFAR_SHAPE)
    assert unet(x, torch.tensor([0, 999])).shape == x.shape
    sizes = []
    h = unet.stem(x)
    for level, block in enumerate(unet.down_blocks):
        h = block(h, unet.time_embedding(torch.tensor([0, 1])))
        sizes.append(h.shape[-1])
        if level < len(unet.downsamples):
            h = unet.downsamples[level](h)
    assert sizes == [32, 16, 8, 4]  # Three stride-2 convolutions: 32 / 2**3 = 4.
    with pytest.raises(ValueError):
        unet(torch.randn(1, 1, 28, 28), torch.tensor([0]))


def test_noise_schedule_and_forward_process():
    model = DiffusionModel()
    assert model.alpha_bars.shape == (1000,)
    assert torch.all(model.alpha_bars[1:] < model.alpha_bars[:-1])  # Signal keeps fading.
    assert model.alpha_bars[-1] < 1e-4  # By t = 999 the image is essentially pure noise.
    x0 = torch.zeros(1, *CIFAR_SHAPE)
    noise = torch.ones(1, *CIFAR_SHAPE)
    x_t = model.add_noise(x0, torch.tensor([999]), noise)
    assert torch.allclose(x_t, (1 - model.alpha_bars[999]).sqrt() * noise)
    assert "betas" not in model.state_dict()  # Only learned weights are saved.


def test_diffusion_training_reduces_loss_on_a_fixed_batch():
    torch.manual_seed(0)
    model = DiffusionModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batch = torch.rand(8, *CIFAR_SHAPE) * 2 - 1
    first = [diffusion_train_step(model, batch, optimizer) for _ in range(3)]
    last = [diffusion_train_step(model, batch, optimizer) for _ in range(25)][-5:]
    assert sum(last) / 5 < sum(first) / 3


def test_ema_moves_slowly_towards_the_current_weights():
    model, ema = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.fill_(1.0)
        ema.weight.fill_(0.0)
    update_ema(ema, model, decay=0.9)
    assert torch.allclose(ema.weight, torch.full((2, 2), 0.1))


def test_ddim_sampling_is_deterministic_per_seed_and_in_range():
    model = DiffusionModel()
    assert diffusion_timesteps(1000, 50)[:3].tolist() == [999, 979, 958]  # 999 - 20.39k, rounded.
    assert diffusion_timesteps(1000, 50)[-1].item() == 0
    first = diffusion_sample(model, 2, steps=10, seed=3)
    assert first.shape == (2, *CIFAR_SHAPE)
    assert first.min() >= 0 and first.max() <= 1
    assert torch.equal(first, diffusion_sample(model, 2, steps=10, seed=3))
    assert not torch.equal(first, diffusion_sample(model, 2, steps=10, seed=4))
    with pytest.raises(ValueError):
        diffusion_timesteps(1000, 0)


def test_energy_model_returns_one_energy_per_image():
    model = get_model("EBM")
    assert model(torch.zeros(5, *CIFAR_SHAPE)).shape == (5,)
    assert not any(isinstance(layer, torch.nn.BatchNorm2d) for layer in model.modules())


def test_langevin_lowers_energy_without_touching_the_weights():
    torch.manual_seed(1)
    model = EnergyModel()
    weights_before = [parameter.clone() for parameter in model.parameters()]
    start = torch.rand(4, *CIFAR_SHAPE) * 2 - 1
    with torch.no_grad():  # Sampling must still work when the caller disabled gradients.
        result = langevin_sample(model, start, steps=30, noise_std=0.0)
    with torch.no_grad():
        assert model(result).mean() < model(start).mean()  # Downhill in energy.
    assert result.min() >= -1 and result.max() <= 1
    assert not result.requires_grad  # Detached: no graph is kept after sampling.
    assert all(parameter.requires_grad for parameter in model.parameters())  # Flags restored.
    assert all(parameter.grad is None for parameter in model.parameters())  # No weight gradients.
    assert all(torch.equal(a, b) for a, b in zip(weights_before, model.parameters()))


def test_ebm_sampling_is_reproducible():
    model = EnergyModel()
    first = ebm_sample(model, 2, steps=5, seed=11)
    assert first.shape == (2, *CIFAR_SHAPE) and first.min() >= 0 and first.max() <= 1
    assert torch.equal(first, ebm_sample(model, 2, steps=5, seed=11))


def test_chain_sampling_continues_stored_chains():
    model = EnergyModel()
    bank = torch.randint(0, 256, (10, *CIFAR_SHAPE), dtype=torch.uint8)
    first = ebm_sample_from_chains(model, bank, 3, steps=0, seed=4)
    # With zero steps, the output is exactly the chosen stored images.
    assert any(torch.allclose(first[0], bank[i].float() / 255, atol=1 / 255) for i in range(10))
    moved = ebm_sample_from_chains(model, bank, 3, steps=5, seed=4)
    assert torch.equal(moved, ebm_sample_from_chains(model, bank, 3, steps=5, seed=4))


def test_replay_buffer_mixes_old_samples_with_fresh_noise():
    source = torch.Generator().manual_seed(0)
    buffer = ReplayBuffer(CIFAR_SHAPE, max_size=200, generator=source)
    assert buffer.images.shape == (128, *CIFAR_SHAPE)
    buffer.push(torch.full((100, *CIFAR_SHAPE), 0.5))
    assert buffer.images.shape[0] == 200  # Oldest samples dropped past max_size.
    batch = buffer.sample(64)
    assert batch.shape == (64, *CIFAR_SHAPE)


def test_ebm_training_step_lowers_the_energy_of_training_data():
    torch.manual_seed(2)
    model = EnergyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.0, 0.999))
    buffer = ReplayBuffer(CIFAR_SHAPE, generator=torch.Generator().manual_seed(2))
    real = torch.zeros(8, *CIFAR_SHAPE)  # A simple "dataset": flat grey images.
    before = [parameter.clone() for parameter in model.parameters()]
    for _ in range(15):
        metrics = ebm_train_step(model, real, buffer, optimizer, langevin_steps=5)
    assert set(metrics) == {"loss", "contrastive", "regularization", "real_energy", "fake_energy"}
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    noise = torch.rand(8, *CIFAR_SHAPE, generator=torch.Generator().manual_seed(5)) * 2 - 1
    with torch.no_grad():
        assert model(real).mean() < model(noise).mean()  # The training data now sits lower in energy.


def test_cifar_helpers_scale_and_flip():
    images = torch.tensor([[[[0, 255]]] * 3], dtype=torch.uint8)  # One 1x2 image, 3 channels.
    assert to_model_range(images).flatten().tolist() == [-1.0, 1.0] * 3
    batches = list(random_batches(images.repeat(4, 1, 1, 1), 2, generator=torch.Generator().manual_seed(0)))
    assert len(batches) == 2 and batches[0].shape == (2, 3, 1, 2)
    assert image_grid(torch.rand(16, *CIFAR_SHAPE), scale=2).size == (276, 276)
