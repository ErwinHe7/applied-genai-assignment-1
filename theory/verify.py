"""Reproduce Assignment 2's CNN arithmetic using only the standard library."""

from __future__ import annotations


def output_size(
    input_size: int,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> int:
    """Return a convolution/pooling axis length with floor rounding."""
    if min(input_size, kernel_size, stride, dilation) <= 0 or padding < 0:
        raise ValueError("Sizes, stride, and dilation must be positive; padding nonnegative")
    effective_kernel = dilation * (kernel_size - 1) + 1
    if input_size + 2 * padding < effective_kernel:
        raise ValueError("The effective kernel cannot exceed the padded input")
    return (input_size + 2 * padding - effective_kernel) // stride + 1


def conv_parameters(input_channels: int, output_channels: int, kernel_size: int) -> int:
    """Count dense convolution weights plus one bias per output channel."""
    return output_channels * (input_channels * kernel_size**2 + 1)


def linear_parameters(input_features: int, output_features: int) -> int:
    """Count fully connected weights plus one bias per output unit."""
    return input_features * output_features + output_features


def main() -> None:
    q1 = (output_size(32, 5), output_size(32, 5), 8)
    assert q1 == (28, 28, 8), q1

    q2_padding = (5 - 1) // 2
    assert q2_padding == 2, q2_padding
    q2 = (output_size(32, 5, padding=q2_padding),) * 2 + (8,)
    assert q2 == (32, 32, 8), q2

    q3 = (output_size(64, 3, stride=2),) * 2
    assert q3 == (31, 31), q3
    valid_starts = tuple(range(0, 64 - 3 + 1, 2))
    assert len(valid_starts) == 31 and valid_starts[-1] == 60, valid_starts

    q4 = (output_size(16, 2, stride=2),) * 2
    assert q4 == (8, 8), q4

    q5_padding = (3 - 1) // 2
    assert q5_padding == 1, q5_padding
    q5_first = output_size(128, 3, padding=q5_padding)
    q5_second = output_size(q5_first, 3, padding=q5_padding)
    assert q5_first == q5_second == 128, (q5_first, q5_second)
    q5 = (q5_second,) * 2

    conv1_size = output_size(64, 3, padding=1)
    pool1_size = output_size(conv1_size, 2, stride=2)
    conv2_size = output_size(pool1_size, 3, padding=1)
    pool2_size = output_size(conv2_size, 2, stride=2)
    assert (conv1_size, pool1_size, conv2_size, pool2_size) == (64, 32, 32, 16)
    flattened = 32 * pool2_size**2
    assert flattened == 8192, flattened

    counts = {
        "conv1": conv_parameters(3, 16, 3),
        "conv2": conv_parameters(16, 32, 3),
        "fc1": linear_parameters(flattened, 100),
        "fc2": linear_parameters(100, 10),
    }
    assert counts == {"conv1": 448, "conv2": 4640, "fc1": 819300, "fc2": 1010}, counts
    total = sum(counts.values())
    assert total == 825398, total

    for index, answer in enumerate((q1, q2, q3, q4, q5), start=1):
        print(f"Question {index}: {' x '.join(map(str, answer))}")
    print(f"Architecture spatial sizes: {conv1_size} -> {pool1_size} -> {conv2_size} -> {pool2_size}")
    print(f"Flattened features: {flattened}")
    for layer, count in counts.items():
        print(f"{layer} parameters: {count:,}")
    print(f"Total parameters: {total:,}")
    print("All arithmetic assertions passed. Question 6 is conceptual; see solutions.md.")


if __name__ == "__main__":
    main()
