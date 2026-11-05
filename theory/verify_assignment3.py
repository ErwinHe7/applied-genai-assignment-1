"""Check every Assignment 3 calculation by hand formula and with real PyTorch layers."""

import math

import torch
from torch import nn


def transposed_size(input_size, kernel, stride, padding=0, output_padding=0):
    return (input_size - 1) * stride - 2 * padding + kernel + output_padding


def pytorch_size(input_size, kernel, stride, padding=0, output_padding=0):
    layer = nn.ConvTranspose2d(1, 1, kernel, stride=stride, padding=padding, output_padding=output_padding)
    return tuple(layer(torch.zeros(1, 1, input_size, input_size)).shape[2:])


def main():
    q1 = transposed_size(8, 4, 2, 1, 1)
    assert q1 == 17 and pytorch_size(8, 4, 2, 1, 1) == (17, 17)
    print("Q1 output size:", q1)

    q2 = transposed_size(8, 4, 3, 1, 1)
    assert q2 == 24 and q2 - q1 == 8 - 1 and pytorch_size(8, 4, 3, 1, 1) == (24, 24)
    print("Q2 stride 3 output size:", q2)

    for input_size, kernel, stride, padding, output_padding in [(7, 4, 2, 1, 0), (14, 4, 2, 1, 0), (5, 3, 2, 1, 1)]:
        size = transposed_size(input_size, kernel, stride, padding, output_padding)
        assert pytorch_size(input_size, kernel, stride, padding, output_padding) == (size, size)
    print("Q3 formula matches PyTorch")

    assert transposed_size(16, 2, 2) == 32 and pytorch_size(16, 2, 2) == (32, 32)
    print("Q4 kernel 2, stride 2, padding 0 gives 32")

    values = [6.0, 8.0, 10.0, 6.0]
    mean = sum(values) / 4
    variance = sum((value - mean) ** 2 for value in values) / 4
    normalized = [(value - mean) / math.sqrt(variance) for value in values]
    assert mean == 7.5 and variance == 2.75
    expected = [-0.9045, 0.3015, 1.5076, -0.9045]
    assert all(abs(a - b) < 5e-5 for a, b in zip(normalized, expected))
    batch_norm = nn.BatchNorm1d(1, affine=False, eps=0.0)
    output = batch_norm(torch.tensor(values).view(4, 1)).view(-1).tolist()
    assert all(abs(a - b) < 1e-5 for a, b in zip(output, normalized))
    print("Q5 normalized:", [round(value, 4) for value in normalized])

    inputs = torch.tensor([-2.0, -0.5, 0.0, 1.5], requires_grad=True)
    nn.LeakyReLU(0.2)(inputs).sum().backward()
    assert inputs.grad.tolist()[0] == inputs.grad.tolist()[1] == torch.tensor(0.2).item()
    relu_inputs = torch.tensor([-2.0, 1.5], requires_grad=True)
    nn.ReLU()(relu_inputs).sum().backward()
    assert relu_inputs.grad.tolist() == [0.0, 1.0]
    print("Q6 and Q7 gradients: ReLU 0 for negatives, LeakyReLU 0.2 for negatives")


if __name__ == "__main__":
    main()
