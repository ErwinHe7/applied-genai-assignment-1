"""Check the required GAN architecture, training mechanics, and helper library."""

import json

import pytest
import torch
from torch import nn, optim

from app.gan import DISCRIMINATOR_PARAMETERS, GENERATOR_PARAMETERS, MODEL_DIR
from helper_lib import data_loader as data_loader_module
from helper_lib.generator import digit_grid, generate_samples, sample_digits
from helper_lib.model import Discriminator, GAN, Generator, get_model
from helper_lib.trainer import gan_train_step, train_gan
from helper_lib.utils import load_gan, save_gan, sha256_file


def recorded_shapes(network, layers, inputs):
    shapes = []
    handles = [layer.register_forward_hook(
        lambda _layer, _inputs, output: shapes.append(tuple(output.shape))
    ) for layer in layers]
    network(inputs)
    for handle in handles:
        handle.remove()
    return shapes


def test_generator_matches_required_architecture():
    model = Generator()
    assert (model.project.in_features, model.project.out_features) == (100, 7 * 7 * 128)
    assert [type(layer) for layer in model.upsample] == [
        nn.ConvTranspose2d, nn.BatchNorm2d, nn.ReLU, nn.ConvTranspose2d, nn.Tanh,
    ]
    for layer, in_channels, out_channels in [
        (model.upsample[0], 128, 64), (model.upsample[3], 64, 1),
    ]:
        assert (layer.in_channels, layer.out_channels) == (in_channels, out_channels)
        assert (layer.kernel_size, layer.stride, layer.padding) == ((4, 4), (2, 2), (1, 1))
    assert model.upsample[1].num_features == 64
    assert recorded_shapes(model, model.upsample, torch.zeros(2, 100)) == [
        (2, 64, 14, 14), (2, 64, 14, 14), (2, 64, 14, 14), (2, 1, 28, 28), (2, 1, 28, 28),
    ]
    assert sum(parameter.numel() for parameter in model.parameters()) == GENERATOR_PARAMETERS == 765761


def test_discriminator_matches_required_architecture():
    model = Discriminator()
    assert [type(layer) for layer in model.features] == [
        nn.Conv2d, nn.LeakyReLU, nn.Conv2d, nn.BatchNorm2d, nn.LeakyReLU,
    ]
    for layer, in_channels, out_channels in [
        (model.features[0], 1, 64), (model.features[2], 64, 128),
    ]:
        assert (layer.in_channels, layer.out_channels) == (in_channels, out_channels)
        assert (layer.kernel_size, layer.stride, layer.padding) == ((4, 4), (2, 2), (1, 1))
    assert model.features[1].negative_slope == model.features[4].negative_slope == 0.2
    assert model.features[3].num_features == 128
    assert recorded_shapes(model, model.features, torch.zeros(2, 1, 28, 28)) == [
        (2, 64, 14, 14), (2, 64, 14, 14), (2, 128, 7, 7), (2, 128, 7, 7), (2, 128, 7, 7),
    ]
    assert [type(layer) for layer in model.classifier] == [nn.Flatten, nn.Linear]
    assert (model.classifier[1].in_features, model.classifier[1].out_features) == (6272, 1)
    assert sum(parameter.numel() for parameter in model.parameters()) == DISCRIMINATOR_PARAMETERS == 138817


def test_outputs_have_required_shapes_and_ranges():
    model = get_model("GAN").eval()
    with torch.inference_mode():
        images = model(torch.randn(3, 100))
        scores = model.discriminator(images)
        probabilities = model.discriminator.probability(images)
    assert images.shape == (3, 1, 28, 28)
    assert images.min() >= -1 and images.max() <= 1
    assert scores.shape == (3, 1)
    assert probabilities.shape == (3, 1)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


@pytest.mark.parametrize("shape", [(100,), (1, 99), (1, 100, 1, 1)])
def test_generator_rejects_wrong_input_shape(shape):
    with pytest.raises(ValueError, match="expects input shape"):
        Generator()(torch.zeros(shape))


@pytest.mark.parametrize("shape", [(1, 28, 28), (1, 3, 28, 28), (1, 1, 32, 32)])
def test_discriminator_rejects_wrong_input_shape(shape):
    with pytest.raises(ValueError, match="expects input shape"):
        Discriminator()(torch.zeros(shape))


def test_get_model():
    assert isinstance(get_model("GAN"), GAN)
    assert sum(parameter.numel() for parameter in get_model("CNN").parameters()) == 825398
    with pytest.raises(ValueError, match="Unknown model"):
        get_model("VAE")


def optimizers(model, generator_lr=2e-4, discriminator_lr=2e-4):
    return {
        "generator": optim.Adam(model.generator.parameters(), lr=generator_lr, betas=(0.5, 0.999)),
        "discriminator": optim.Adam(model.discriminator.parameters(), lr=discriminator_lr, betas=(0.5, 0.999)),
    }


def weights(network):
    return [parameter.detach().clone() for parameter in network.parameters()]


def changed(before, network):
    return any(not torch.equal(old, new) for old, new in zip(before, network.parameters()))


def test_each_training_step_updates_only_the_intended_network():
    torch.manual_seed(0)
    images = torch.rand(8, 1, 28, 28) * 2 - 1
    criterion = nn.BCEWithLogitsLoss()

    model = get_model("GAN").train()
    generator, discriminator = weights(model.generator), weights(model.discriminator)
    gan_train_step(model, images, criterion, optimizers(model, generator_lr=0.0))
    assert changed(discriminator, model.discriminator)
    assert not changed(generator, model.generator)

    model = get_model("GAN").train()
    generator, discriminator = weights(model.generator), weights(model.discriminator)
    metrics = gan_train_step(model, images, criterion, optimizers(model, discriminator_lr=0.0))
    assert changed(generator, model.generator)
    assert not changed(discriminator, model.discriminator)
    assert set(metrics) == {"d_loss", "g_loss", "d_real", "d_fake"}
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


def test_train_gan_runs_epochs_and_returns_the_model():
    torch.manual_seed(0)
    loader = [(torch.rand(8, 1, 28, 28) * 2 - 1, torch.zeros(8)) for _ in range(2)]
    model = get_model("GAN")
    seen = []
    trained = train_gan(model, loader, nn.BCEWithLogitsLoss(), optimizers(model), epochs=2,
                        on_epoch_end=lambda epoch, metrics: seen.append(epoch))
    assert trained is model
    assert seen == [1, 2]


def test_data_loader_scales_pixels_to_generator_range(monkeypatch):
    from PIL import Image

    class FakeMNIST(torch.utils.data.Dataset):
        def __init__(self, root, train, download, transform):
            self.transform = transform

        def __len__(self):
            return 4

        def __getitem__(self, index):
            pixels = Image.fromarray(torch.tensor([[0, 255]] * 2, dtype=torch.uint8).numpy(), mode="L")
            return self.transform(pixels), 0

    monkeypatch.setattr(data_loader_module.datasets, "MNIST", FakeMNIST)
    images, _labels = next(iter(data_loader_module.get_data_loader("unused", batch_size=2)))
    assert images.min() == -1 and images.max() == 1


def test_sampling_is_reproducible_and_restores_mode():
    model = get_model("GAN").train()
    first = sample_digits(model, 8, seed=7)
    assert model.generator.training
    assert first.min() >= 0 and first.max() <= 1
    assert torch.equal(first, sample_digits(model, 8, seed=7))
    assert torch.equal(first, sample_digits(model.generator, 8, seed=7))
    assert not torch.equal(first, sample_digits(model, 8, seed=8))


def test_inference_does_not_depend_on_other_images_in_the_batch():
    generator = get_model("GAN").generator.eval()
    noise = torch.randn(8, 100)
    with torch.inference_mode():
        assert torch.allclose(generator(noise)[:4], generator(noise[:4]), atol=1e-6)


def test_digit_grid_layout_and_scale():
    images = torch.zeros(16, 1, 28, 28)
    assert digit_grid(images).size == (122, 122)
    assert digit_grid(images, scale=4).size == (488, 488)
    assert digit_grid(images).mode == "L"


def test_generate_samples_plots_a_grid():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    generate_samples(get_model("GAN"), "cpu", num_samples=10)
    assert len(plt.gcf().axes) == 1
    plt.close("all")


def test_checkpoint_round_trip(tmp_path):
    model = get_model("GAN").eval()
    path = tmp_path / "gan.pt"
    save_gan(model, path)
    restored = load_gan(path)
    assert not restored.training
    noise = torch.randn(4, 100)
    with torch.inference_mode():
        assert torch.equal(model(noise), restored(noise))


def test_bundled_checkpoint_matches_metadata_and_generates_varied_digits():
    metadata = json.loads((MODEL_DIR / "gan_training_metrics.json").read_text(encoding="utf-8"))
    assert metadata["checkpoint_sha256"] == sha256_file(MODEL_DIR / "mnist_gan.pt")
    evaluation = metadata["evaluation"]
    assert evaluation["classifier_test_accuracy"] > 0.98
    assert all(count > 0 for count in evaluation["predicted_class_counts"].values())
    images = sample_digits(load_gan(MODEL_DIR / "mnist_gan.pt"), 16, seed=42)
    assert images.std(dim=0).mean() > 0.1  # Different noise must give different digits.
    assert 0.03 < images.mean() < 0.3  # Mostly dark background with bright strokes.
