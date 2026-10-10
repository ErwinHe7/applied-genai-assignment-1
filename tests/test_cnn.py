"""Check the required architecture and preprocessing contract independently."""

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image
import torch
from torch import nn

from app.cnn import AssignmentCNN, CIFAR10_CLASSES
from app.preprocessing import CIFAR10_MEAN, CIFAR10_STD, inference_transform


def test_required_architecture_and_intermediate_shapes():
    model = AssignmentCNN()
    assert [type(layer) for layer in model.features] == [
        nn.Conv2d, nn.ReLU, nn.MaxPool2d, nn.Conv2d, nn.ReLU, nn.MaxPool2d,
    ]
    assert [type(layer) for layer in model.classifier] == [
        nn.Flatten, nn.Linear, nn.ReLU, nn.Linear,
    ]
    assert sum(parameter.numel() for parameter in model.parameters()) == 825398
    shapes = []
    handles = [layer.register_forward_hook(
        lambda _layer, _inputs, output: shapes.append(tuple(output.shape))
    ) for layer in model.features]
    with torch.inference_mode():
        output = model(torch.zeros(2, 3, 64, 64))
    for handle in handles:
        handle.remove()
    assert shapes == [
        (2, 16, 64, 64), (2, 16, 64, 64), (2, 16, 32, 32),
        (2, 32, 32, 32), (2, 32, 32, 32), (2, 32, 16, 16),
    ]
    assert output.shape == (2, 10)
    for convolution, in_channels, out_channels in [
        (model.features[0], 3, 16), (model.features[3], 16, 32),
    ]:
        assert convolution.in_channels == in_channels
        assert convolution.out_channels == out_channels
        assert convolution.kernel_size == (3, 3)
        assert convolution.stride == (1, 1)
        assert convolution.padding == (1, 1)
    assert model.classifier[1].in_features == 8192
    assert model.classifier[1].out_features == 100
    assert model.classifier[3].out_features == 10


@pytest.mark.parametrize("shape", [(3, 64, 64), (1, 3, 32, 32), (1, 1, 64, 64)])
def test_rejects_wrong_model_input_shape(shape):
    with pytest.raises(ValueError, match="expects input shape"):
        AssignmentCNN()(torch.zeros(shape))


def test_inference_preprocessing_scaling_normalization_and_rgb_conversion():
    transform = inference_transform()
    pixels = transform(Image.new("RGB", (93, 57), color=(255, 128, 0)))
    assert pixels.shape == (3, 64, 64)
    assert pixels.dtype == torch.float32
    expected = torch.tensor([
        (value / 255.0 - mean) / std
        for value, mean, std in zip((255, 128, 0), CIFAR10_MEAN, CIFAR10_STD)
    ])
    assert torch.allclose(pixels[:, 12, 20], expected, atol=1e-6)
    grayscale = transform(Image.new("L", (17, 27), color=128))
    assert grayscale.shape == (3, 64, 64)
    rgba = transform(Image.new("RGBA", (17, 27), color=(255, 128, 0, 0)))
    assert torch.allclose(rgba[:, 12, 20], expected, atol=1e-6)


def test_class_indices_match_official_cifar10_order():
    assert CIFAR10_CLASSES == (
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    )


def test_cross_entropy_backpropagates_in_eval_mode_for_assigned_layers():
    torch.manual_seed(2026)
    model = AssignmentCNN()
    inputs = torch.rand(2, 3, 64, 64)
    targets = torch.tensor([1, 7])
    model.train()
    training_logits = model(inputs)
    model.eval()
    evaluation_logits = model(inputs)
    # These layers contain no Dropout or BatchNorm: eval mode changes no outputs.
    assert torch.equal(training_logits, evaluation_logits)
    loss = nn.CrossEntropyLoss()(evaluation_logits, targets)
    loss.backward()
    # eval() toggles layer behavior; it does not disable autograd or optimization.
    for parameter in [model.features[0].weight, model.classifier[3].weight]:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad).item() > 0


def test_trained_checkpoint_and_recorded_evaluation_are_consistent():
    root = Path(__file__).resolve().parents[1]
    checkpoint = root / "models/cifar10_cnn.pt"
    metadata = json.loads((root / "models/training_metrics.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == metadata["checkpoint_sha256"]
    assert metadata["class_names"] == list(CIFAR10_CLASSES)
    assert metadata["split"]["training"] == 45000
    assert metadata["split"]["validation"] == 5000
    assert metadata["test"]["samples"] == 10000
    assert metadata["test"]["evaluation_count"] == 1
    assert metadata["test"]["accuracy"] == metadata["test"]["correct"] / 10000
    assert sum(sum(row) for row in metadata["test"]["confusion_matrix"]) == 10000
    selected_epoch = metadata["validation"]["selected_epoch"]
    selected = metadata["history"][selected_epoch - 1]["validation"]
    assert selected["accuracy"] == max(row["validation"]["accuracy"]
                                       for row in metadata["history"])
    assert selected["accuracy"] == metadata["validation"]["accuracy"]
    model = AssignmentCNN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    with torch.inference_mode():
        probabilities = model(inference_transform()(
            Image.open(root / "examples/cifar10_test_0.png")
        ).unsqueeze(0)).softmax(dim=1)
    assert torch.isfinite(probabilities).all()
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(1), atol=1e-6)
