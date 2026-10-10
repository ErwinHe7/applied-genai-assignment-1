"""The assignment's exact two-convolution, ten-class CNN architecture."""

import torch
from torch import nn

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


class AssignmentCNN(nn.Module):
    """Classify N x 3 x 64 x 64 RGB tensors; return N x 10 logits.

    Softmax belongs to inference: CrossEntropyLoss consumes these raw logits.
    The architecture is deliberately identical to the assignment specification.
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(32 * 16 * 16, 100),
            nn.ReLU(),
            nn.Linear(100, len(CIFAR10_CLASSES)),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or tuple(inputs.shape[1:]) != (3, 64, 64):
            raise ValueError("AssignmentCNN expects input shape (batch, 3, 64, 64).")
        return self.classifier(self.features(inputs))
